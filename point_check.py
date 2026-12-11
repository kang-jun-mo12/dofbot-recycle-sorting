"""집게 끝을 로봇 좌표 (x, y) 의 판 위 dz cm 에 내리고 외부 카메라로 찍는다 (빨간 + = 그 점의 판 위 위치).
사용: python point_check.py X Y [dz] [grip]"""
import sys, time, urllib.request, cv2, numpy as np
import pick_place_calib as M, scene
x, y = float(sys.argv[1]), float(sys.argv[2]); dz = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
grip = float(sys.argv[4]) if len(sys.argv) > 4 else 6
M.TEMPO = 0.5
z = M.plate_at(x, y) + dz
p = M.pitch_for(x, y, [z, z + 4], near=80)
M.slow_to(M.pose(x, y, z + 4, p, grip)); M.send(M.pose(x, y, z, p, grip), 800, extra=0.4); time.sleep(float(__import__("os").environ.get("HOLD", "1.0")))
print("target", x, y, "z", round(z, 2), "pitch", p, "measured", [round(v, 1) for v in M.get()["servos"]])
shot = cv2.imdecode(np.frombuffer(urllib.request.urlopen(f"http://{M.PI}:8090/external_full.jpg", timeout=10).read(), np.uint8), 1)
M.send(M.pose(x, y, z + 4, p, grip), 600, extra=0.2); M.go_rest()
cal = scene.calib_from_image(shot)
rv, tv = np.asarray(cal["rvec"], float).reshape(3, 1), np.asarray(cal["tvec"], float).reshape(3, 1)
q = cv2.fisheye.projectPoints(np.array([[[x, y, M.plate_at(x, y) * 0]]], float), rv, tv, cal["K"], cal["D"])[0].reshape(2)
qz = cv2.fisheye.projectPoints(np.array([[[x, y, dz]]], float), rv, tv, cal["K"], cal["D"])[0].reshape(2)
X, Y = q.astype(int); cv2.drawMarker(shot, (X, Y), (0, 0, 255), cv2.MARKER_CROSS, 50, 3)
cv2.drawMarker(shot, tuple(qz.astype(int)), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 30, 2)
cv2.imwrite("cam_ref/point_check.jpg", shot[max(0, Y - 260):Y + 200, max(0, X - 300):X + 300]); print("saved cam_ref/point_check.jpg")
