# -*- coding: utf-8 -*-
import cv2
import numpy as np
import time
import threading
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import pycuda.compiler
import zmq
import json

# =======================================================
# ZMQ sender (Jetson1 -> Jetson0)
# =======================================================
class ZMQSender:
    def __init__(self, target_ip="163.180.179.240", port=5555):
        """
        target_ip: 데이터를 받을 젯슨0의 IP
        port: 수신 측이 bind한 포트
        구조: Jetson0 = PULL(bind), Jetson1 = PUSH(connect)
        """
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUSH)
        self.addr = f"tcp://{target_ip}:{port}"
        print(f"[ZMQ] Connecting PUSH -> {self.addr}")
        self.socket.connect(self.addr)
        print("[ZMQ] Connected.")

    def send_points(self, selected_objects):
        """
        selected_objects: [
            {
                "side": "left" or "right",
                "x": int,
                "y": int,
                "contour": [[x0,y0],[x1,y1],...]
            },
            ...
        ]

        보낼 JSON 형식:
        {
          "points": [
            {"side": "left",  "x": 42,  "y": 380},
            {"side": "right", "x": 310, "y": 360}
          ],
          "segments": [
            {
              "side": "left",
              "contour": [[x0,y0],[x1,y1],...]
            },
            {
              "side": "right",
              "contour": [[x0,y0],[x1,y1],...]
            }
          ]
        }
        """
        points_payload = []
        segments_payload = []

        for obj in selected_objects:
            points_payload.append({
                "side": obj["side"],
                "x": int(obj["x"]),
                "y": int(obj["y"]),
            })
            segments_payload.append({
                "side": obj["side"],
                "contour": [[int(px), int(py)] for (px, py) in obj["contour"]]
            })

        msg = {
            "points": points_payload,
            "segments": segments_payload
        }

        self.socket.send_json(msg)
        print(f"[ZMQ] sent {json.dumps(msg)[:200]} ...")  # 너무 길면 잘라서 프린트


# =======================================================
# SegNet-based contour visualization (blue lanes + attachment check)
# =======================================================

class VideoStream:
    def __init__(self, pipeline):
        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            print("Failed to open video stream.")
            self.running = False
            return
        self.running = True
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.running = False
                break
            self.frame = frame

    def read(self):
        return (True, self.frame.copy()) if self.running and hasattr(self, "frame") else (False, None)

    def stop(self):
        self.running = False
        if self.cap.isOpened():
            self.cap.release()


# =======================================================
# TensorRT SegNet model
# =======================================================
ARGMAX_KERNEL_CODE = """
__global__ void argmax_kernel(const float* inference_output, unsigned char* mask_output, int num_classes, int height, int width) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = height * width;
    if (tid < total) {
        float max_val = -1.0f;
        int max_idx = 0;
        for (int c = 0; c < num_classes; ++c) {
            float val = inference_output[c * total + tid];
            if (val > max_val) { max_val = val; max_idx = c; }
        }
        mask_output[tid] = (unsigned char)max_idx;
    }
}
"""

class TRTModel:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.host_buffers, self.device_buffers = {}, {}
        self.input_names, self.output_names = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host_mem = cuda.pagelocked_empty(abs(trt.volume(shape)), dtype)
            dev_mem = cuda.mem_alloc(host_mem.nbytes)
            self.host_buffers[name], self.device_buffers[name] = host_mem, dev_mem
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        self.input_name, self.output_name = self.input_names[0], self.output_names[0]
        out_shape = self.engine.get_tensor_shape(self.output_name)
        self.num_classes, self.height, self.width = out_shape[1:]
        mask_size = self.height * self.width
        self.device_mask_buffer = cuda.mem_alloc(mask_size)
        self.host_mask_buffer = cuda.pagelocked_empty(mask_size, dtype=np.uint8)

        module = pycuda.compiler.SourceModule(ARGMAX_KERNEL_CODE)
        self.argmax_kernel = module.get_function("argmax_kernel")

    def infer_gpu_argmax(self, image_np):
        np.copyto(self.host_buffers[self.input_name], image_np.ravel())
        cuda.memcpy_htod_async(self.device_buffers[self.input_name], self.host_buffers[self.input_name], self.stream)

        for name in self.input_names:
            self.context.set_tensor_address(name, int(self.device_buffers[name]))
        for name in self.output_names:
            self.context.set_tensor_address(name, int(self.device_buffers[name]))

        self.context.set_input_shape(self.input_name, image_np.shape)
        self.context.execute_async_v3(stream_handle=self.stream.handle)

        block, grid = 256, (self.height * self.width + 255) // 256
        self.argmax_kernel(
            self.device_buffers[self.output_name], self.device_mask_buffer,
            np.int32(self.num_classes), np.int32(self.height), np.int32(self.width),
            block=(block, 1, 1), grid=(grid, 1), stream=self.stream
        )

        cuda.memcpy_dtoh_async(self.host_mask_buffer, self.device_mask_buffer, self.stream)
        self.stream.synchronize()
        return self.host_mask_buffer.reshape(self.height, self.width)


# =======================================================
# Frame preprocessing
# =======================================================
def preprocess_frame(frame, model_input_shape):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (model_input_shape[3], model_input_shape[2]))
    return (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, :]


# =======================================================
# Post-processing (contours, target points & segments)
#
# 단계
# 1) lane_contours 추출
# 2) contour마다 boundingRect 계산
# 3) bounding box 내부에서 contour fill 한 submask에서
#    '가장 아래쪽 y 중에서 가장 오른쪽 x' 픽셀을 찾아 그 contour 대표점(br_x, br_y)으로 사용
# 4) 이 대표점을 center_x 기준 왼/오로 분류하고 dist 정렬
# 5) 최종 최대 2개 선택 규칙:
#       - 양쪽 모두 있으면 왼1개 + 오른1개
#       - 한쪽만 있으면 그쪽에서 상위 2개
# 6) 선택된 contour 전체 모양도 리턴 (ZMQ segments 용)
# =======================================================
def postprocess_output(frame, pred_mask, color_map):
    """
    return:
        output_img,
        blue_bottom_points,
        selected_objects  # list[dict] 길이 0~2
            [
                {
                    "side": "left" or "right",
                    "x": br_x,
                    "y": br_y,
                    "dist_to_center": ...,
                    "contour": [[x0,y0],[x1,y1],...]
                },
                ...
            ]
    """
    pred_mask = cv2.resize(pred_mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    output = frame.copy()
    h, w = frame.shape[:2]
    center_x = w // 2

    blue_bottom_points = []
    lane_contours = []

    # === 모든 contour 탐색 및 그리기 ===
    lane_class_id = 1  # 필요시 수정
    for cid in range(1, len(color_map)):
        mask = np.where(pred_mask == cid, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        color = tuple(int(c) for c in color_map[cid])
        cv2.drawContours(output, contours, -1, color, 2)

        if cid == lane_class_id:
            for cnt in contours:
                if cv2.contourArea(cnt) < 300:
                    continue
                lane_contours.append(cnt)
                bottom = max(cnt[:, 0, :], key=lambda p: p[1])
                blue_bottom_points.append((bottom[0], bottom[1]))

    # === 좌표축 / 안내선 표시 ===
    cv2.line(output, (0, h - 50), (w, h - 50), (255, 255, 255), 1)
    cv2.line(output, (50, 0), (50, h), (255, 255, 255), 1)
    cv2.line(output, (center_x, 0), (center_x, h), (255, 255, 255), 1)

    tick_interval = 100
    for x_tick in range(50, w, tick_interval):
        cv2.line(output, (x_tick, h - 55), (x_tick, h - 45), (255, 255, 255), 1)
        cv2.putText(output, str(x_tick), (x_tick - 20, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    for y_tick in range(0, h - 50, tick_interval):
        cv2.line(output, (45, y_tick), (55, y_tick), (255, 255, 255), 1)
        cv2.putText(output, str(y_tick), (60, y_tick + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # === 왼쪽 차선 bottom point 표시 (디버그용)
    for bx, by in blue_bottom_points:
        if bx < center_x:
            cv2.circle(output, (bx, by), 6, (0, 255, 255), -1)
            cv2.putText(output, f"({bx},{by})", (bx - 45, by - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    # === contour별로 "세그+박스 교차 중 가장 오른쪽 하단" 픽셀과 전체 contour 좌표 추출
    left_candidates = []   # each: dict {x,y,dist,contour}
    right_candidates = []  # same structure

    for cnt in lane_contours:
        # bounding box
        x, y, bw, bh = cv2.boundingRect(cnt)

        # 시각화: bounding box
        cv2.rectangle(output, (x, y), (x + bw, y + bh), (255, 255, 255), 1)

        # contour 좌표를 bounding box 기준으로 옮겨서 submask 채우기
        submask = np.zeros((bh, bw), dtype=np.uint8)
        shifted_cnt = cnt.copy()
        shifted_cnt[:, 0, 0] = shifted_cnt[:, 0, 0] - x
        shifted_cnt[:, 0, 1] = shifted_cnt[:, 0, 1] - y

        # submask에 contour fill
        cv2.drawContours(submask, [shifted_cnt], contourIdx=-1, color=255, thickness=-1)

        # 실제 차지하는 픽셀들
        ys, xs = np.where(submask > 0)
        if ys.size == 0:
            continue

        # 가장 아래쪽(y 최대) 중에서 가장 오른쪽(x 최대) 픽셀
        max_y_rel = np.max(ys)
        xs_on_bottom_row = xs[ys == max_y_rel]
        max_x_rel = np.max(xs_on_bottom_row)

        br_x = x + int(max_x_rel)
        br_y = y + int(max_y_rel)

        # contour 전체 점 리스트 (이미지 좌표로)
        contour_points_list = [(int(px), int(py)) for (px, py) in cnt[:, 0, :]]

        # 디버그 텍스트
        cv2.putText(output, f"BRseg({br_x},{br_y})", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        dist = abs(center_x - br_x)

        cand = {
            "x": br_x,
            "y": br_y,
            "dist": dist,
            "contour": contour_points_list
        }

        if br_x < center_x:
            left_candidates.append(cand)
        else:
            right_candidates.append(cand)

    # === 중앙선 기준 거리로 정렬
    left_candidates.sort(key=lambda c: c["dist"])
    right_candidates.sort(key=lambda c: c["dist"])

    # === 최종 선택 규칙 적용 (최대 2개)
    selected_objects = []  # list of dicts with side/x/y/dist/contour

    if left_candidates and right_candidates:
        # 왼쪽에서 제일 가까운 하나 + 오른쪽에서 제일 가까운 하나
        left_obj = left_candidates[0].copy()
        left_obj["side"] = "left"
        selected_objects.append(left_obj)

        right_obj = right_candidates[0].copy()
        right_obj["side"] = "right"
        selected_objects.append(right_obj)

    elif left_candidates:
        # 왼쪽만 -> 상위 2개까지
        for cand in left_candidates[:2]:
            obj = cand.copy()
            obj["side"] = "left"
            selected_objects.append(obj)

    elif right_candidates:
        # 오른쪽만 -> 상위 2개까지
        for cand in right_candidates[:2]:
            obj = cand.copy()
            obj["side"] = "right"
            selected_objects.append(obj)

    # === 시각화 + 디버그 라벨
    purple = (200, 0, 200)
    for idx, obj in enumerate(selected_objects):
        px = int(obj["x"])
        py = int(obj["y"])
        side = obj["side"]
        cv2.circle(output, (px, py), 6, purple, -1)
        cv2.putText(
            output,
            f"*{idx}({px},{py}) {side}",
            (px - 45, py - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            purple,
            1
        )

    # selected_objects 구조:
    # [
    #   {
    #     "side": "left"/"right",
    #     "x": ...,
    #     "y": ...,
    #     "dist": ...,
    #     "contour": [(x0,y0), (x1,y1), ...]
    #   },
    #   ...
    # ]
    return output, blue_bottom_points, selected_objects


# =======================================================
# Main loop
# =======================================================
def main():
    RTSP_URL = "rtsp://163.180.179.239:8554/cam"
    ENGINE_PATH = "nia_segnet_fp16.engine"
    MODEL_SHAPE = (1, 3, 512, 1024)
    COLOR_MAP = np.array([
        [0, 0, 0],       # background
        [255, 0, 0],     # red: crosswalk
        [0, 255, 0],     # green: stop line
        [0, 0, 255]      # blue: lane
    ], dtype=np.uint8)

    print("Loading TensorRT engine...")
    model = TRTModel(ENGINE_PATH)
    print("Engine loaded successfully.")

    print("Starting GStreamer RTSP stream...")
    stream = VideoStream(
        f"rtspsrc location={RTSP_URL} latency=0 ! rtph264depay ! h264parse ! nvv4l2decoder ! nvvidconv ! "
        f"video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink drop=true sync=false"
    )
    if not stream.running:
        return

    # ZMQ sender 준비 (Jetson1 -> Jetson0)
    sender = ZMQSender(target_ip="163.180.179.240", port=5555)

    cv2.namedWindow("Lane Contours + Attachment", cv2.WINDOW_AUTOSIZE)

    try:
        while stream.running:
            ret, frame = stream.read()
            if not ret:
                time.sleep(0.01)
                continue

            input_data = preprocess_frame(frame, MODEL_SHAPE)
            pred_mask = model.infer_gpu_argmax(input_data)

            # postprocess_output:
            #   contour 기반으로 대표점 + contour 전체를 추출
            #   최대 2개의 객체를 selected_objects로 반환
            result, blue_bottom_points, selected_objects = postprocess_output(frame, pred_mask, COLOR_MAP)

            # ===== 여기서 ZMQ로 전송 =====
            if selected_objects:
                sender.send_points(selected_objects)

            # ===== 디스플레이 =====
            cv2.imshow("Lane Contours + Attachment", result)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        stream.stop()
        cv2.destroyAllWindows()
        print("Program terminated.")


if __name__ == "__main__":
    main()
