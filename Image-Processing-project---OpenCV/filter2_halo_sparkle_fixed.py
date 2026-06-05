import cv2
import numpy as np
import threading
import time
import os
import urllib.request
from queue import Queue, Empty


# ============================================================
# 파일 경로 헬퍼: 이미지 파일을 .py 파일과 같은 폴더에서 찾게 함
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def asset_path(filename: str) -> str:
    return os.path.join(BASE_DIR, filename)


# 수족관 배경 로드
_AQUARIUM_BG_RAW = cv2.imread(asset_path("aquarium.png"), cv2.IMREAD_COLOR)
_aquarium_cache: dict = {}

def get_aquarium_bg(target_w: int, target_h: int):
    key = (target_w, target_h)
    if key not in _aquarium_cache:
        if _AQUARIUM_BG_RAW is None:
            fallback = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            fallback[:, :] = [80, 60, 10]
            _aquarium_cache[key] = fallback
        else:
            _aquarium_cache[key] = cv2.resize(_AQUARIUM_BG_RAW, (target_w, target_h))
    return _aquarium_cache[key]



# ============================================================
# 0. YuNet 모델 자동 다운로드 (이전 구조 유지)
# ============================================================
def download_yunet_model():
    model_dir = "models"
    model_path = os.path.join(model_dir, "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    if not os.path.exists(model_path) or os.path.getsize(model_path) < 100_000:
        if os.path.exists(model_path):
            os.remove(model_path)
        print("📥 YuNet 모델 다운로드 중...")
        url = (
            "https://raw.githubusercontent.com/opencv/opencv_zoo/"
            "9871e4a1796191ef64b63897103138b72da9bf74/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req) as resp, open(model_path, "wb") as f:
                f.write(resp.read())
            size = os.path.getsize(model_path)
            print(f"✅ 다운로드 완료 ({size:,} bytes)")
            if size < 100_000:
                raise ValueError("파일이 너무 작습니다.")
        except Exception as e:
            print(f"❌ 다운로드 실패: {e}")
    return model_path


# ============================================================
# ✅ 해상도 축소 유지 (960x540)
# ============================================================
CAM_W, CAM_H = 960, 540


# ============================================================
# 1. 비동기 웹캠 스트림 (구조 유지)
# ============================================================
class WebcamStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.stopped = False
        self.frame   = None
        self._lock   = threading.Lock()

    def start(self):
        threading.Thread(target=self._update, daemon=True).start()
        return self

    def _update(self):
        while not self.stopped:
            ok, frame = self.stream.read()
            if not ok:
                self.stopped = True
                break
            with self._lock:
                self.frame = frame

    def read(self):
        with self._lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.stopped = True
        self.stream.release()


# ============================================================
# 하트 이미지 로드 및 캐싱 (구 버전의 핵심 알고리즘 반영)
# ============================================================
# 격자무늬 제거를 위해 알파 채널을 무시하고 3채널(BGR) 이미지로만 읽습니다.
HEART_IMG = cv2.imread(asset_path("heart.png"), cv2.IMREAD_COLOR)

if HEART_IMG is None:
    print("⚠️ 경고: 'heart.png' 이미지를 불러올 수 없습니다. 경로를 확인하세요.")
else:
    print("✅ 'heart.png' 로드 완료 (구 버전 방식 마스크 처리 준비)")

# 리사이즈 이미지 및 구 버전 마스크용 캐시
_heart_cache: dict = {}

def get_resized_heart_with_mask(target_w: int):
    """구 버전의 핑크색 추출 마스크 알고리즘을 적용한 하트 및 알파 마스크 반환"""
    if target_w not in _heart_cache:
        if HEART_IMG is None:
            return None, None
        
        # 구 버전의 비율 맞춤형 리사이즈 로직
        ratio = HEART_IMG.shape[0] / HEART_IMG.shape[1]
        th = max(int(target_w * ratio), 1)
        resized_heart = cv2.resize(HEART_IMG, (target_w, th))
        
        # --- 🌟 핑크색만 추출하여 격자무늬 완벽 제거 ---
        heart_hsv = cv2.cvtColor(resized_heart, cv2.COLOR_BGR2HSV)
        
        # 진한 핑크부터 연한 핑크까지 가두는 범위
        lower_pink = np.array([140, 30, 50])
        upper_pink = np.array([180, 255, 255])
        
        # 핑크만 255(흰색), 격자무늬 배경은 0(검은색) 마스크 생성
        pink_mask = cv2.inRange(heart_hsv, lower_pink, upper_pink)
        
        # 테두리 가다듬고 float32 정규화 (0.0 ~ 1.0)
        alpha_channel = cv2.GaussianBlur(pink_mask, (3, 3), 0) / 255.0
        custom_alpha_mask = cv2.merge([alpha_channel, alpha_channel, alpha_channel])
        # ---------------------------------------------------------------------
        
        _heart_cache[target_w] = (resized_heart, custom_alpha_mask)
        if len(_heart_cache) > 10:
            _heart_cache.pop(next(iter(_heart_cache)))
            
    return _heart_cache[target_w]


# ============================================================
# 2. 필터 함수
# ============================================================

def filter_sketch(frame: np.ndarray, bbox) -> np.ndarray:
    """🐠 수족관 크로마키 + 파란 필터 (최경량)"""
    h, w = frame.shape[:2]
    aquarium_bg = get_aquarium_bg(w, h).astype(np.float32)

    if not bbox:
        return aquarium_bg.astype(np.uint8)

    bx, by, bw, bh = bbox

    # ── 1. 타원형 마스크 (사람 실루엣) ──
    person_mask = np.zeros((h, w), dtype=np.float32)

    # 몸통 포함 타원 중심/반경
    ec_x = bx + bw // 2
    ec_y = by + int(bh * 0.9)
    er_x = int(bw * 0.7)
    er_y = int(bh * 1.0)

    cv2.ellipse(person_mask,
                (ec_x, ec_y), (er_x, er_y),
                0, 0, 360, 1.0, -1)

    # 경계 부드럽게 (한 번만)
    person_mask = cv2.GaussianBlur(person_mask, (81, 81), 0)
    person_mask_3 = cv2.merge([person_mask, person_mask, person_mask])

    result = frame.astype(np.float32)

    # ── 2. 배경 합성 ──
    blended = aquarium_bg * (1.0 - person_mask_3) + result * person_mask_3

    # ── 3. 색감 보정 (밝기 유지하면서 수중 느낌만) ──
    b, g, r = cv2.split(blended)
    r = np.clip(r * 0.75, 0, 255)   # 붉은색 약하게만 억제
    g = np.clip(g * 0.90, 0, 255)   # 녹색 거의 유지
    b = np.clip(b * 1.15, 0, 255)   # 파란색 살짝 강화
    result_out = cv2.merge([b, g, r])

    # ── 4. 얼굴에 연한 청록 필터 ──
    ex1, ey1 = max(0, bx - 10), max(0, by - 10)
    ex2, ey2 = min(w, bx + bw + 10), min(h, by + bh + 10)
    face_roi = result_out[ey1:ey2, ex1:ex2].copy()
    rh, rw = face_roi.shape[:2]
    if rh > 0 and rw > 0:
        oY, oX = np.ogrid[:rh, :rw]
        odist = np.sqrt(((oX - rw/2) / (rw/2 + 1e-5))**2 +
                        ((oY - rh/2) / (rh/2 + 1e-5))**2)
        oval = np.clip(1.0 - odist, 0.0, 1.0).astype(np.float32)
        oval_3 = cv2.merge([oval, oval, oval])
        teal = np.full_like(face_roi, [130, 100, 30], dtype=np.float32)
        result_out[ey1:ey2, ex1:ex2] = (
            face_roi * (1.0 - oval_3 * 0.18) + teal * (oval_3 * 0.18)
        )

    return result_out.astype(np.uint8) 


# ============================================================
# 천사링 / 스파클 이미지 로드 및 캐싱
# ============================================================
# IMREAD_UNCHANGED로 읽으면 PNG 투명도(alpha)가 있는 경우 그대로 활용 가능
HALO_IMG = cv2.imread(asset_path("1780416773924_image.png"), cv2.IMREAD_UNCHANGED)
SPARKLE_IMG = cv2.imread(asset_path("1780417133356_image.png"), cv2.IMREAD_UNCHANGED)

if HALO_IMG is None:
    print("⚠️ 경고: 천사링 이미지를 불러올 수 없습니다. 파일명/위치를 확인하세요.")
else:
    print("✅ 천사링 이미지 로드 완료")

if SPARKLE_IMG is None:
    print("⚠️ 경고: 스파클 이미지를 불러올 수 없습니다. 파일명/위치를 확인하세요.")
else:
    print("✅ 스파클 이미지 로드 완료")

_halo_cache: dict = {}
_sparkle_cache: dict = {}


def make_overlay_bgr_and_alpha(img: np.ndarray, target_w: int, mode: str):
    """이미지를 리사이즈하고 BGR 이미지 + 3채널 알파 마스크를 반환"""
    if img is None:
        return None, None

    ratio = img.shape[0] / img.shape[1]
    target_h = max(int(target_w * ratio), 1)
    resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # PNG 투명 채널이 있으면 그걸 알파로 사용
    if len(resized.shape) == 3 and resized.shape[2] == 4:
        bgr = resized[:, :, :3]
        alpha = resized[:, :, 3].astype(np.float32) / 255.0
    else:
        bgr = resized[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        if mode == "halo":
            # 흰색/밝은 배경은 제거하고 링 부분만 남김
            # 너무 빡세지 않게 245 기준 사용
            _, mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
            mask = cv2.GaussianBlur(mask, (5, 5), 0)
            alpha = mask.astype(np.float32) / 255.0

        elif mode == "sparkle":
            # 스파클이 흰색/노란색/밝은색이어도 잡히도록 넉넉하게 마스크 생성
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)

            # 1) 노란빛 스파클
            yellow_mask = cv2.inRange(hsv, np.array([12, 20, 80]), np.array([45, 255, 255]))

            # 2) 완전 흰 배경이 아닌 밝은 반짝임
            #    배경이 거의 흰색이면 제외하고, 약간 색/명암 차이가 있는 픽셀을 살림
            non_white = cv2.threshold(gray, 248, 255, cv2.THRESH_BINARY_INV)[1]
            bright = cv2.inRange(v, 120, 255)
            sparkle_mask = cv2.bitwise_and(non_white, bright)

            mask = cv2.bitwise_or(yellow_mask, sparkle_mask)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)
            mask = cv2.GaussianBlur(mask, (7, 7), 0)
            alpha = mask.astype(np.float32) / 255.0
        else:
            alpha = np.ones(gray.shape, dtype=np.float32)

    alpha = np.clip(alpha, 0.0, 1.0)
    alpha_3 = cv2.merge([alpha, alpha, alpha])
    return bgr, alpha_3


def get_resized_halo_with_mask(target_w: int):
    if target_w not in _halo_cache:
        _halo_cache[target_w] = make_overlay_bgr_and_alpha(HALO_IMG, target_w, "halo")
        if len(_halo_cache) > 10:
            _halo_cache.pop(next(iter(_halo_cache)))
    return _halo_cache[target_w]


def get_resized_sparkle_with_mask(target_w: int):
    if target_w not in _sparkle_cache:
        _sparkle_cache[target_w] = make_overlay_bgr_and_alpha(SPARKLE_IMG, target_w, "sparkle")
        if len(_sparkle_cache) > 10:
            _sparkle_cache.pop(next(iter(_sparkle_cache)))
    return _sparkle_cache[target_w]


def overlay_image(base: np.ndarray, overlay: np.ndarray, alpha: np.ndarray, x: int, y: int, strength: float = 1.0):
    """base 위에 overlay를 알파 블렌딩. 화면 밖으로 나가도 안전하게 처리."""
    if overlay is None or alpha is None:
        return base

    h, w = overlay.shape[:2]
    H, W = base.shape[:2]

    x1, x2 = max(0, x), min(W, x + w)
    y1, y2 = max(0, y), min(H, y + h)

    if (x2 - x1) <= 0 or (y2 - y1) <= 0:
        return base

    ox1 = x1 - x
    ox2 = ox1 + (x2 - x1)
    oy1 = y1 - y
    oy2 = oy1 + (y2 - y1)

    roi = base[y1:y2, x1:x2].astype(np.float32)
    ov = overlay[oy1:oy2, ox1:ox2].astype(np.float32)
    al = alpha[oy1:oy2, ox1:ox2].astype(np.float32) * strength
    al = np.clip(al, 0.0, 1.0)

    blended = ov * al + roi * (1.0 - al)
    base[y1:y2, x1:x2] = blended.astype(np.uint8)
    return base


# ============================================================
# filter_cartoon → filter_halo 교체
# ============================================================
def filter_halo(frame: np.ndarray, bbox) -> np.ndarray:
    """😇 천사링 + 스파클 필터: 얼굴 위에 링과 반짝임을 안정적으로 표시"""
    result = frame.copy()
    if not bbox:
        return result

    x, y, w, h = bbox
    y_off = int(np.sin(time.time() * 2.5) * 6)

    # 1) 헤일로 크기/위치
    halo_w = max(int(w * 1.45), 80)
    resized_halo, halo_alpha = get_resized_halo_with_mask(halo_w)

    if resized_halo is not None:
        halo_h = resized_halo.shape[0]
        halo_x = x + w // 2 - halo_w // 2
        # 너무 위로 잘리지 않도록 얼굴 위쪽 근처에 배치
        halo_y = y - int(halo_h * 0.75) + y_off
        result = overlay_image(result, resized_halo, halo_alpha, halo_x, halo_y, strength=1.0)
    else:
        halo_h = max(int(w * 0.30), 20)
        halo_x = x
        halo_y = y - halo_h + y_off
        cv2.ellipse(result, (x + w // 2, halo_y + halo_h // 2),
                    (w // 2, max(w // 9, 8)), 0, 0, 360,
                    (255, 220, 100), 4, cv2.LINE_AA)

    # 2) 스파클 크기/위치
    sparkle_w = max(int(w * 2.25), 120)
    resized_sparkle, sparkle_alpha = get_resized_sparkle_with_mask(sparkle_w)

    if resized_sparkle is not None:
        sparkle_h = resized_sparkle.shape[0]
        flicker = 0.75 + 0.25 * abs(np.sin(time.time() * 4.1 + 1.0))

        # 기존 코드보다 아래로 내려서 화면 밖으로 안 잘리게 함
        sparkle_x = x + w // 2 - sparkle_w // 2
        sparkle_y = halo_y - int(sparkle_h * 0.15)

        # 얼굴 아래까지 덮지 않도록 최소한만 제한
        max_bottom = y + int(h * 0.20)
        if sparkle_y + sparkle_h > max_bottom:
            sparkle_y = max_bottom - sparkle_h

        result = overlay_image(result, resized_sparkle, sparkle_alpha,
                               sparkle_x, sparkle_y, strength=flicker)

    return result


def filter_heart(frame: np.ndarray, bbox) -> np.ndarray:
    """🎯 하트 필터: 구 버전의 핑크색 추출 마스크 공식을 현 구조에 완벽 이식"""
    result = frame.copy()
    if not bbox:
        return result
    x, y, w, h = bbox

    # 구 버전 비율 적용: 얼굴 가로폭의 1.3배 크기로 설정
    nw = int(w * 1.3)
    resized_heart, custom_alpha_mask = get_resized_heart_with_mask(nw)

    # 둥실둥실 움직이는 효과용 오프셋
    y_off = int(np.sin(time.time() * 3.5) * 8)

    if resized_heart is not None:
        nh = resized_heart.shape[0]
        
        # 구 버전 위치 선정 로직: 얼굴 가로 중앙 정렬 및 y축으로 85% 위로 안착
        nx = x - int((nw - w) / 2)
        ny = y - int(nh * 0.85) + y_off
        
        # 화면 경계를 벗어나는 상황에 대한 예외 처리 (슬라이싱 경계 계산)
        x1, x2 = max(0, nx), min(result.shape[1], nx + nw)
        y1, y2 = max(0, ny), min(result.shape[0], ny + nh)
        
        if (x2 - x1) > 0 and (y2 - y1) > 0:
            # 원본 화면의 ROI 추출
            roi = result[y1:y2, x1:x2].astype(np.float32)
            
            # 잘려나간 화면 경계 좌표에 맞게 하트 이미지와 마스크도 동기화하여 잘라냄
            # (구 버전의 [0:y2-y1, 0:x2-x1] 조절 방식을 유연하게 처리)
            hx1 = x1 - nx
            hx2 = hx1 + (x2 - x1)
            hy1 = y1 - ny
            hy2 = hy1 + (y2 - y1)
            
            cropped_heart_bgr = resized_heart[hy1:hy2, hx1:hx2].astype(np.float32)
            cropped_alpha_mask = custom_alpha_mask[hy1:hy2, hx1:hx2]
            
            # ✨ 구 버전 핵심 알파 블렌딩 합성 수식 그대로 적용
            composite = (cropped_heart_bgr * cropped_alpha_mask) + (roi * (1.0 - cropped_alpha_mask))
            
            # 원본 프레임 영역에 uint8 타입으로 안전하게 덮어쓰기
            result[y1:y2, x1:x2] = composite.astype('uint8')
    else:
        # Fallback 기본 하트 도형 그리기 로직
        cx, cy = x + w // 2, y - 35 + y_off
        r = max(w // 8, 15)
        cv2.circle(result, (cx - r // 2, cy), r // 2, (0, 0, 220), -1)
        cv2.circle(result, (cx + r // 2, cy), r // 2, (0, 0, 220), -1)
        pts = np.array([[cx - r, cy], [cx + r, cy], [cx, cy + r + 4]], np.int32)
        cv2.fillPoly(result, [pts], (0, 0, 220))
        
    return result


def filter_mosaic(frame: np.ndarray, bbox) -> np.ndarray:
    """모자이크 필터 (이전 구조 유지)"""
    result = frame.copy()
    if not bbox:
        return result
    x, y, w, h = bbox
    roi = result[y:y+h, x:x+w]
    if roi.size == 0:
        return result
    bk = max(w // 10, 8)
    sw, sh = max(w // bk, 2), max(h // bk, 2)
    small     = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(small, (w, h),  interpolation=cv2.INTER_NEAREST)
    result[y:y+h, x:x+w] = pixelated
    return result


# ============================================================
# 필터 메타 정보 및 스레드 워커 클래스 (구조 유지)
# ============================================================
FILTER_INFO = [
    {"name": "Aquarium",  "color": (200, 180, 60)},
    {"name": "Halo", "color": (255,  220, 80)},
    {"name": "Heart",   "color": (150, 100, 255)},
    {"name": "Mosaic",  "color": (100, 200, 255)},
]
FILTER_FUNCS = [filter_sketch, filter_halo, filter_heart, filter_mosaic]


class FilterWorker(threading.Thread):
    def __init__(self, filter_id: int):
        super().__init__(daemon=True)
        self.filter_id    = filter_id
        self.input_queue  = Queue(maxsize=1)
        self.output_queue = Queue(maxsize=1)

    def run(self):
        while True:
            try:
                frame, bbox = self.input_queue.get(timeout=1.0)
                processed   = FILTER_FUNCS[self.filter_id](frame, bbox)
                self._put(processed)
            except Empty:
                continue
            except Exception as e:
                print(f"[Worker {self.filter_id}] 오류: {e}")

    def _put(self, frame):
        if self.output_queue.full():
            try:
                self.output_queue.get_nowait()
            except Empty:
                pass
        self.output_queue.put(frame)


# ============================================================
# UI 렌더링 헬퍼 함수 (구조 유지)
# ============================================================
def draw_label(img, text, pos, color, font_scale=0.6, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    pad  = 4
    cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + baseline + pad), (20, 20, 20), -1)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def draw_face_box(img, bbox, color=(0, 255, 180), thickness=2):
    if bbox is None:
        return
    x, y, w, h = bbox
    L = min(w, h) // 5
    for (c, p1, p2) in [
        ((x, y),     (x+L, y),     (x, y+L)),
        ((x+w, y),   (x+w-L, y),   (x+w, y+L)),
        ((x, y+h),   (x+L, y+h),   (x, y+h-L)),
        ((x+w, y+h), (x+w-L, y+h), (x+w, y+h-L)),
    ]:
        cv2.line(img, c, p1, color, thickness, cv2.LINE_AA)
        cv2.line(img, c, p2, color, thickness, cv2.LINE_AA)


# ============================================================
# 비동기 얼굴 검출 워커 스레드 (구조 유지)
# ============================================================
class FaceDetectorWorker(threading.Thread):
    def __init__(self, model_path, w, h):
        super().__init__(daemon=True)
        self._detector = cv2.FaceDetectorYN.create(
            model=model_path, config="",
            input_size=(w, h),
            score_threshold=0.55, nms_threshold=0.3,
        )
        self.W, self.H      = w, h
        self.input_queue    = Queue(maxsize=1)
        self.bbox           = None
        self._result_lock   = threading.Lock()

    def run(self):
        while True:
            try:
                frame = self.input_queue.get(timeout=1.0)
                _, faces = self._detector.detect(frame)
                bbox = None
                if faces is not None and len(faces) > 0:
                    fx, fy, fw, fh = map(int, faces[0][:4])
                    px, py = int(fw * 0.15), int(fh * 0.15)
                    bx = max(0, fx - px)
                    by = max(0, fy - py)
                    bbox = (bx, by,
                            min(self.W - bx, fw + px * 2),
                            min(self.H - by, fh + py * 2))
                with self._result_lock:
                    self.bbox = bbox
            except Empty:
                continue

    def submit(self, frame):
        if self.input_queue.empty():
            self.input_queue.put(frame)

    def get_bbox(self):
        with self._result_lock:
            return self.bbox


# ============================================================
# 5. 메인 루프 (구조 유지)
# ============================================================
def main():
    print("=" * 55)
    print(" 🎭 AI 실시간 4분할 필터 포토부스 [하트 격자 무늬 완벽 해결 버전]")
    print("=" * 55)
    print(" [Space] : 화면 순차 캡처 (1→2→3→4)")
    print(" [R] : 캡처 초기화")
    print(" [S] : 4분할 화면 저장")
    print(" [Q/ESC] : 종료")
    print("=" * 55)

    yunet_path = download_yunet_model()

    webcam = WebcamStream(src=0).start()
    time.sleep(0.8)

    init_frame = webcam.read()
    if init_frame is None:
        print("❌ 카메라를 열 수 없습니다.")
        return

    H, W   = init_frame.shape[:2]
    HALF_W = W // 2
    HALF_H = H // 2

    # 얼굴 검출 워커 시작
    face_worker = FaceDetectorWorker(yunet_path, W, H)
    face_worker.start()
    print(f"✅ YuNet 로드 완료 (입력 해상도: {W}x{H})")

    # 필터 처리 워커 4개 시작
    workers = [FilterWorker(i) for i in range(4)]
    for wk in workers:
        wk.start()

    freeze_step    = 0
    frozen_frames  = [None] * 4
    latest_results = [None] * 4
    prev_time       = time.time()

    while True:
        frame = webcam.read()
        if frame is None:
            continue

        frame = cv2.flip(frame, 1)

        detect_frame = cv2.GaussianBlur(frame,(5,5),0)

        # ── 얼굴 검출 워커에 현재 프레임 전송 ──
        face_worker.submit(detect_frame)
        bbox = face_worker.get_bbox()

        # ── 각 필터 워커에 프레임 분배 및 결과 획득 ──
        for i, wk in enumerate(workers):
            if i >= freeze_step and wk.input_queue.empty():
                wk.input_queue.put((frame.copy(), bbox))
            try:
                latest_results[i] = wk.output_queue.get_nowait()
            except Empty:
                if latest_results[i] is None:
                    latest_results[i] = frame.copy()

        # ── 4분할 그리드 화면 구성 ──
        grid_cells = []
        for i in range(4):
            src  = frozen_frames[i] if i < freeze_step else latest_results[i]
            if src is None:
                src = frame

            cell = cv2.resize(src, (HALF_W, HALF_H))

            # 1, 2번 화면(Sketch, Cartoon)만 얼굴 초록색 가이드 박스 표시
            if i >= freeze_step and bbox and i < 2:
                sb = (bbox[0]//2, bbox[1]//2, bbox[2]//2, bbox[3]//2)
                draw_face_box(cell, sb)

            is_frozen = i < freeze_step
            label = f"[{i+1}] {FILTER_INFO[i]['name']} {'FREEZE' if is_frozen else 'LIVE'}"
            color = (80, 80, 255) if is_frozen else FILTER_INFO[i]["color"]
            draw_label(cell, label, (8, 24), color)

            if is_frozen:
                cv2.rectangle(cell, (0, 0), (HALF_W-1, HALF_H-1), (80, 80, 255), 3)

            grid_cells.append(cell)

        top    = np.hstack((grid_cells[0], grid_cells[1]))
        bottom = np.hstack((grid_cells[2], grid_cells[3]))
        canvas = np.vstack((top, bottom))

        # ── 하단 UI 정보 출력 (FPS 및 캡처 개수) ──
        curr_time = time.time()
        fps       = 1.0 / max(curr_time - prev_time, 1e-5)
        prev_time = curr_time
        draw_label(canvas, f"FPS:{fps:.0f}", (8, H - 10), (0, 255, 200))

        cap_text = f"CAPTURED: {freeze_step}/4"
        if freeze_step == 4:
            cap_text += " COMPLETE! [S]save [R]reset"
        draw_label(canvas, cap_text, (W // 2 - 140, H - 10), (255, 220, 80))

        cv2.imshow("AI 4-Split Filter Booth", canvas)

        key = cv2.waitKey(1) & 0xFF

        # 키 제어 이벤트 처리
        if key == ord(' '):
            if freeze_step < 4 and latest_results[freeze_step] is not None:
                frozen_frames[freeze_step] = latest_results[freeze_step].copy()
                freeze_step += 1
                print(f" 📸 [{freeze_step}/4] 캡처 - {FILTER_INFO[freeze_step-1]['name']}")
                if freeze_step == 4:
                    print(" ✨ 완료! [S]저장 [R]리셋")
        elif key in (ord('r'), ord('R')):
            freeze_step, frozen_frames = 0, [None] * 4
            print(" 🔄 리셋")
        elif key in (ord('s'), ord('S')):
            fn = f"output_{int(time.time())}.png"
            cv2.imwrite(fn, canvas)
            print(f" 💾 저장 완료: {fn}")
        elif key in (ord('q'), ord('Q'), 27):
            print(" 👋 포토부스를 종료합니다.")
            break

    webcam.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()