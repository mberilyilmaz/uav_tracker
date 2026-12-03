"""Test icin sentetik video + MOT formatinda gercek (GT) etiket uretir."""
import numpy as np, cv2, sys
def main(out="demo.mp4", gt="demo_gt.txt", T=300, W=960, H=540, n=3, seed=7):
    rng = np.random.default_rng(seed); pad = 120
    nz = lambda s: (lambda a: (a - a.mean()) / a.std())(cv2.GaussianBlur(rng.normal(0, 1, (H + 2 * pad, W + 2 * pad)).astype(np.float32), (0, 0), s))
    g = 120 + 28 * nz(25) + 10 * nz(4) + np.linspace(25, -25, H + 2 * pad)[:, None]
    bg = np.clip(np.stack([g + 12, g + 4, g - 8], 2), 0, 255).astype(np.uint8)
    p = rng.uniform([250, 150], [700, 400], (n, 2)); ang = rng.uniform(0, 6.28, n)
    v = np.stack([np.cos(ang), np.sin(ang)], 1) * rng.uniform(2, 4.5, (n, 1)); a = np.zeros((n, 2))
    base = rng.uniform(14, 26, n); asp = rng.uniform(1.0, 1.5, n); ph = rng.uniform(0, 6.28, n)
    cam = np.zeros(2); c0 = np.array([W / 2, H / 2])
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H)); lines = []
    for t in range(T):
        a = 0.92 * a + rng.normal(0, 0.25, (n, 2)) + 0.003 * (c0 - p); v = v + a
        sp = np.linalg.norm(v, axis=1, keepdims=True); v = np.where(sp > 7.5, v / sp * 7.5, v); p = p + v
        for k in range(n):
            if p[k, 0] < 40 or p[k, 0] > W - 40: v[k, 0] *= -1
            if p[k, 1] < 40 or p[k, 1] > H - 40: v[k, 1] *= -1
        cam = np.clip(cam + rng.normal(0, 1.2, 2) + (rng.normal(0, 6, 2) if rng.random() < 0.03 else 0), -pad + 10, pad - 10)
        ci = np.round(cam).astype(int)
        fr = bg[pad + ci[1]: pad + ci[1] + H, pad + ci[0]: pad + ci[0] + W].copy()
        h = base; w = h * asp * (1 + 0.15 * np.sin(0.2 * t + ph))
        for k in range(n):
            cx, cy = p[k] - ci; col = (35, 35, 40)
            cv2.ellipse(fr, (int(cx), int(cy)), (max(2, int(w[k] * .3)), max(2, int(h[k] * .22))), 0, 0, 360, col, -1)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    q = (int(cx + sx * w[k] * .45), int(cy + sy * h[k] * .4))
                    cv2.line(fr, (int(cx), int(cy)), q, col, 1); cv2.circle(fr, q, max(2, int(h[k] * .13)), col, -1)
            lines.append(f"{t+1},{k+1},{cx-w[k]/2:.1f},{cy-h[k]/2:.1f},{w[k]:.1f},{h[k]:.1f},1,1,1")
        fr = np.clip(fr.astype(np.float32) + rng.normal(0, 4, fr.shape), 0, 255).astype(np.uint8)
        vw.write(fr)
    vw.release(); open(gt, "w").write("\n".join(lines))
if __name__ == "__main__": main(*sys.argv[1:2] or [])
