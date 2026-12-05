"""Subject mattes for text-behind-subject, colour isolation and silhouette flashes (r05 JEFF/ROCKET, r12 Black Widow,
hawkeye, r13). Models: rembg ONNX (u2net_human_seg for people, isnet-general-use for creatures/props), weights from the
rembg GitHub release into ~/.u2net. ~6 s per 1080x1920 frame on 2 CPU cores; cache per segment.

    m = subject_mask(rgb, 'isnet-general-use')          # float32 HxW 0..1
    out = behind(rgb, text_rgba, m)                       # background -> text -> subject on top
"""
import numpy as np
_S = {}


def subject_mask(rgb, model='isnet-general-use'):
    from rembg import new_session, remove
    from PIL import Image
    if model not in _S: _S[model] = new_session(model)
    return np.asarray(remove(Image.fromarray(rgb), session=_S[model], only_mask=True), np.float32) / 255


def behind(rgb, text_rgba, mask, feather=1.5):
    """composite text between background and subject. text_rgba: HxWx4 uint8 (premultiplied not required)"""
    import cv2
    if feather: mask = cv2.GaussianBlur(mask, (0, 0), feather)
    a = text_rgba[..., 3:4].astype(np.float32) / 255
    out = rgb.astype(np.float32) * (1 - a) + text_rgba[..., :3].astype(np.float32) * a
    out = out * (1 - mask[..., None]) + rgb.astype(np.float32) * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def isolate(rgb, mask, keep_sat=1.0, bg_sat=0.0):
    """colour isolation (r05 10.2 s: world goes grey, the red title and subject keep colour)"""
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= bg_sat + (keep_sat - bg_sat) * mask
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
