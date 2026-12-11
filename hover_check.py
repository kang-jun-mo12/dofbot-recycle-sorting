"""집게 위치 점검: 물체 중심 바로 위 dz cm 에 (최대로 벌린) 집게 끝을 띄우고 외부 카메라로 찍어, 모델이 계산한 집게 끝
위치(빨간 +)와 물체 중심(초록 +)을 사진에 그린다. 끝나면 접힌 자세로 돌아감.
사용: python hover_check.py <yolo 클래스 이름 (예: bottle_lying)> [dz]"""
import sys, time, json, urllib.request, cv2, numpy as np
import pick_place_calib as M, scene_yolo, scene
cls, dz = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
M.TEMPO = 0.5
img = cv2.imdecode(np.frombuffer(urllib.request.urlopen(f"http://{M.PI}:8090/external_full.jpg", timeout=10).read(), np.uint8), 1)
cal, objs = scene_yolo.analyse(img)
o = next(o for o in objs if o["yolo_cls"] == cls)
# 물체 중심: 마스크를 물체 높이 절반에서 로봇 좌표로 (누운 병 3.5 cm)
ys, xs = np.nonzero(o["mask"]); h2 = 1.75
G = cal["p2r"](np.c_[xs, ys][::50].astype(float), h2); c = G.mean(0)
z = M.plate_at(*c) + h2 * 2 + dz
p = M.pitch_for(c[0], c[1], [z], near=80)
s = M.pose(c[0], c[1], z, p, 6)
print("object centre", c.round(2), "fingertip target z", round(z, 1), "pitch", p, "servos", [round(v, 1) for v in s])
M.slow_to(s); time.sleep(1.5)
print("measured", [round(v, 1) for v in M.get()["servos"]])
shot = cv2.imdecode(np.frombuffer(urllib.request.urlopen(f"http://{M.PI}:8090/external_full.jpg", timeout=10).read(), np.uint8), 1)
M.go_rest()
rv, tv = np.asarray(cal["rvec"], float).reshape(3, 1), np.asarray(cal["tvec"], float).reshape(3, 1)
proj = lambda P: cv2.fisheye.projectPoints(np.asarray(P, float).reshape(-1, 1, 3), rv, tv, cal["K"], cal["D"])[0].reshape(-1, 2)
tip = proj([[c[0], c[1], z]])[0]; ctr = proj([[c[0], c[1], M.plate_at(*c) + h2]])[0]
for q, col in ((tip, (0, 0, 255)), (ctr, (0, 255, 0))):
    x, y = q.astype(int); cv2.drawMarker(shot, (x, y), col, cv2.MARKER_CROSS, 60, 4)
x, y = ctr.astype(int); crop = shot[max(0, y - 350):y + 250, max(0, x - 350):x + 350]
cv2.imwrite("cam_ref/hover_check.jpg", crop); print("saved cam_ref/hover_check.jpg", "tip px", tip.round(), "centre px", ctr.round())
