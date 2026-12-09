"""Printable markers at exact physical size (PNG at a given DPI; print at 100% scale, no 'fit to page').

  python tools/make_markers.py --out markers --dpi 600
Creates:
  cube_face_<id>.png   5 faces (ids 40-44, DICT_4X4_100), black square = --cube-marker-mm, white border
  floor_<id>.png       6 floor markers (ids 0-5), black square = --floor-mm
  table_30.png         optional table scale bar marker (id 30)
  charuco_A3.png       ChArUco board for intrinsic calibration (squares --sq-mm, markers --mk-mm)
After printing, MEASURE every black square with calipers and put the measured sizes in survey.json.
"""
import argparse, os
import numpy as np, cv2

D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)


def marker_png(mid, black_mm, border_mm, dpi):
    px = int(round(black_mm / 25.4 * dpi))
    b = int(round(border_mm / 25.4 * dpi))
    m = cv2.aruco.generateImageMarker(D, mid, px)
    img = cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(img, f'id {mid}  {black_mm:.1f} mm', (b // 4, img.shape[0] - b // 4), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.4, b / 150), 128, 1, cv2.LINE_AA)
    return img


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='markers'); ap.add_argument('--dpi', type=int, default=600)
    ap.add_argument('--cube-marker-mm', type=float, default=80.0); ap.add_argument('--cube-side-mm', type=float, default=100.0)
    ap.add_argument('--floor-mm', type=float, default=200.0); ap.add_argument('--sq-mm', type=float, default=30.0)
    ap.add_argument('--mk-mm', type=float, default=22.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    border = (a.cube_side_mm - a.cube_marker_mm) / 2
    for mid in range(40, 45):
        cv2.imwrite(os.path.join(a.out, f'cube_face_{mid}.png'), marker_png(mid, a.cube_marker_mm, border, a.dpi))
    for mid in range(6):
        cv2.imwrite(os.path.join(a.out, f'floor_{mid}.png'), marker_png(mid, a.floor_mm, 25, a.dpi))
    cv2.imwrite(os.path.join(a.out, 'table_30.png'), marker_png(30, 80.0, 15, a.dpi))
    board = cv2.aruco.CharucoBoard((9, 12), a.sq_mm / 1000, a.mk_mm / 1000, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    px_per_mm = a.dpi / 25.4
    img = board.generateImage((int(9 * a.sq_mm * px_per_mm), int(12 * a.sq_mm * px_per_mm)), marginSize=0)
    cv2.imwrite(os.path.join(a.out, 'charuco_9x12.png'), img)
    print('written to', a.out, '- print at 100% scale and measure with calipers')
