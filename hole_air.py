"""누운 요플레 구멍 잡기 동작만 공중에서 재현 (컵 없이): 14:14 시도와 같은 경로를 UP cm 높여 밀어 넣고 -> 오므렸다 ->
벌리고 -> 되돌아 나와 -> 접힌 자세. 사용: python hole_air.py [UP=1.0] [HOLD=3] [FWD=0]"""
import sys, time, math, numpy as np
import pick_place_calib as M, bag_pick as B
UP = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
HOLD = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
FWD = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0     # close this much further toward the cup (same start point)
rim = np.array([18.4, -4.8]); g = np.array([24.2, -7.3])          # 14:14:50 run
u_rim = (rim - g) / np.linalg.norm(rim - g)
B.HOLE["top"] += UP
g = g + g / np.linalg.norm(g) * FWD
B.HOLE["back"] += FWD
pts, ok, why = B.hole_slide(g, rim, u_rim)
print("plan:", why, "| ok" if ok else "| (checks would refuse - running in the air anyway)")
roll = 180
M.ROLL = roll
sx, sy, sz, sp = pts[0]
PL = M.plate_at(g[0], g[1])
print(f"start ({sx:.1f}, {sy:.1f}) {sz - PL:.1f} up, pitch {sp:.0f} -> end ({pts[-1][0]:.1f}, {pts[-1][1]:.1f}) "
      f"{pts[-1][2] - PL:.1f} up, pitch {pts[-1][3]:.0f}")
M.slow_to(B.pose_r(sx, sy, sz + 4.0, sp, B.OPEN, roll), per_deg=14, minms=900)
M.send(B.pose_r(sx, sy, sz, sp, B.OPEN, roll), 500, extra=0.1)
M.glide([B.pose_r(x, y, z, q, B.OPEN, roll) for x, y, z, q in pts[1:]], 200 * (len(pts) - 1))
x, y, z, q = pts[-1]
print("slid in - closing")
M.send(B.pose_r(x, y, z, q, 170, roll), 900, extra=0.2)
time.sleep(HOLD)
M.send(B.pose_r(x, y, z, q, B.OPEN, roll), 600, extra=0.2)
M.glide([B.pose_r(x, y, z, q, B.OPEN, roll) for x, y, z, q in pts[::-1][1:]], 200 * (len(pts) - 1))
M.send(B.pose_r(sx, sy, sz + 4.0, sp, B.OPEN, roll), 500, extra=0.1)
M.go_rest()
print("back at rest")
