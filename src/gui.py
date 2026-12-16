import json
import sys
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.classical_cards import ClassicalCardRecognizer
from src.classical_rps import ClassicalRPSRecognizer
from src.yolo_detector import YOLODetector

ARTIFACTS_DIR = Path("artifacts")

def draw_prediction_box(
    image_bgr: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    label: str,
    confidence: float,
    color: tuple[int, int, int] = (0, 200, 0),
) -> np.ndarray:
    vis = image_bgr.copy()
    if bbox is None:
        return vis
    x1, y1, x2, y2 = bbox
    text = f"{label} ({confidence:.2f})"
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    y_text = max(y1-6, th+8)
    cv2.rectangle(vis, (x1, y_text-th-6), (x1+tw+8, y_text+2), color, -1)
    cv2.putText(vis, text, (x1+4, y_text-2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    
    return vis

def make_info_placeholder(text_lines: list[str], width: int = 360, height: int = 300) -> np.ndarray:
    canvas = np.full((height, width, 3), 38, dtype=np.uint8)
    y = 60
    for line in text_lines:
        cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
        y+=32
    
    return canvas

class ObjectRecognitionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("IF4073 Tugas 4 - Pengenalan Objek (Metode Klasik & YOLO)")
        # Skala layar (1.0 = 96 DPI) supaya ukuran jendela ikut membesar di layar HiDPI
        self.ui_scale = max(1.0, root.winfo_fpixels("1i") / 96.0)
        s = self.ui_scale
        self.root.geometry(f"{int(1260 * s)}x{int(760 * s)}")
        self.root.minsize(int(1100 * s), int(680 * s))

        self.current_bgr: np.ndarray | None = None
        self.last_composite_bgr: np.ndarray | None = None

        # State kamera real-time
        self.cap: cv2.VideoCapture | None = None
        self.webcam_running = False
        self.last_webcam_frame: np.ndarray | None = None
        self.last_webcam_raw: np.ndarray | None = None  # frame asli tanpa anotasi, untuk disimpan bersama snapshot

        self._load_models()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _load_models(self):
        cfg_path = ARTIFACTS_DIR / "yolo_config.json"
        if cfg_path.exists():
            yolo_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            yolo_cfg = {
                "rps": {"weights": "artifacts/rps_yolo_best.pt", "conf_threshold": 0.25, "iou_threshold": 0.45},
                "cards": {"weights": "artifacts/cards_yolo_best.pt", "conf_threshold": 0.25, "iou_threshold": 0.45},
            }

        self.yolo_cfg = yolo_cfg
        self.rps_classical = ClassicalRPSRecognizer(ARTIFACTS_DIR / "rps_classical.joblib")
        self.cards_classical = ClassicalCardRecognizer(ARTIFACTS_DIR / "cards_classical.joblib")
        self.rps_yolo = YOLODetector(
            yolo_cfg["rps"]["weights"],
            conf_threshold=yolo_cfg["rps"]["conf_threshold"],
            iou_threshold=yolo_cfg["rps"]["iou_threshold"],
        )
        self.cards_yolo = YOLODetector(
            yolo_cfg["cards"]["weights"],
            conf_threshold=yolo_cfg["cards"]["conf_threshold"],
            iou_threshold=yolo_cfg["cards"]["iou_threshold"],
        )

    def _build_ui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.tab_image = ttk.Frame(self.notebook)
        self.tab_webcam = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_image, text="  1. Pengenalan Citra (Klasik vs YOLO)  ")
        self.notebook.add(self.tab_webcam, text="  2. Deteksi Real-Time Webcam (YOLO Bonus)  ")

        self._build_image_tab()
        self._build_webcam_tab()

    # =========================================================================
    # TAB 1: PENGENALAN CITRA STATIS
    # =========================================================================
    def _build_image_tab(self):
        ctrl_frame = ttk.LabelFrame(self.tab_image, text="Kontrol Pengujian Citra", padding=10)
        ctrl_frame.pack(fill=tk.X, padx=8, pady=6)

        ttk.Button(ctrl_frame, text="Pilih Citra...", command=self._open_image).grid(row=0, column=0, padx=6, pady=4)

        ttk.Label(ctrl_frame, text="Permasalahan:").grid(row=0, column=1, padx=(12, 4))
        self.task_var = tk.StringVar(value="rps")
        task_cb = ttk.Combobox(
            ctrl_frame,
            textvariable=self.task_var,
            state="readonly",
            width=26,
            values=["rps", "cards"],
        )
        task_cb.grid(row=0, column=2, padx=4)
        task_cb.bind("<<ComboboxSelected>>", lambda _: self._on_setting_changed())

        ttk.Label(ctrl_frame, text="Metode:").grid(row=0, column=3, padx=(12, 4))
        self.method_var = tk.StringVar(value="classical")
        method_cb = ttk.Combobox(
            ctrl_frame,
            textvariable=self.method_var,
            state="readonly",
            width=16,
            values=["classical", "yolo"],
        )
        method_cb.grid(row=0, column=4, padx=4)
        method_cb.bind("<<ComboboxSelected>>", lambda _: self._on_setting_changed())

        ttk.Label(ctrl_frame, text="YOLO Conf:").grid(row=0, column=5, padx=(12, 4))
        self.conf_var = tk.DoubleVar(value=self.yolo_cfg["rps"]["conf_threshold"])
        self.conf_spin = ttk.Spinbox(
            ctrl_frame,
            from_=0.05,
            to=0.95,
            increment=0.05,
            textvariable=self.conf_var,
            width=6,
            command=self._run_inference,
        )
        self.conf_spin.grid(row=0, column=6, padx=4)

        ttk.Button(ctrl_frame, text="Jalankan Pengenalan", command=self._run_inference).grid(row=0, column=7, padx=10)
        ttk.Button(ctrl_frame, text="Simpan Hasil PNG", command=self._save_composite).grid(row=0, column=8, padx=4)

        # Panel hasil numerik
        res_frame = ttk.LabelFrame(self.tab_image, text="Hasil Pengenalan & Waktu Pemrosesan", padding=10)
        res_frame.pack(fill=tk.X, padx=8, pady=4)

        self.lbl_file = ttk.Label(res_frame, text="Berkas: -", font=("Segoe UI", 10))
        self.lbl_file.pack(side=tk.LEFT, padx=10)

        self.lbl_pred = ttk.Label(res_frame, text="Prediksi Kelas: -", font=("Segoe UI", 12, "bold"), foreground="#0b6623")
        self.lbl_pred.pack(side=tk.LEFT, padx=24)

        self.lbl_conf = ttk.Label(res_frame, text="Confidence: -", font=("Segoe UI", 11))
        self.lbl_conf.pack(side=tk.LEFT, padx=20)

        self.lbl_time = ttk.Label(res_frame, text="Waktu Proses: -", font=("Segoe UI", 11, "bold"), foreground="#1a4e8a")
        self.lbl_time.pack(side=tk.LEFT, padx=20)

        # 3 Panel Visualisasi
        vis_frame = ttk.Frame(self.tab_image)
        vis_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)
        # uniform: lebar ketiga panel tetap sama walau ukuran citranya berbeda
        vis_frame.columnconfigure(0, weight=1, uniform="vis")
        vis_frame.columnconfigure(1, weight=1, uniform="vis")
        vis_frame.columnconfigure(2, weight=1, uniform="vis")
        vis_frame.rowconfigure(0, weight=1)

        self.panel_orig = self._create_image_panel(vis_frame, "1. Citra Masukan", 0)
        self.panel_inter = self._create_image_panel(vis_frame, "2. Pemrosesan Antara (Fitur / Segmentasi)", 1)
        self.panel_out = self._create_image_panel(vis_frame, "3. Hasil Deteksi & Klasifikasi", 2)

    def _create_image_panel(self, parent: ttk.Frame, title: str, col: int) -> ttk.Label:
        box = ttk.LabelFrame(parent, text=title, padding=6)
        box.grid(row=0, column=col, sticky="nsew", padx=4, pady=4)
        lbl = ttk.Label(box, text="Belum ada citra", anchor="center")
        lbl.pack(fill=tk.BOTH, expand=True)
        return lbl

    def _on_setting_changed(self):
        task = self.task_var.get()
        self.conf_var.set(self.yolo_cfg[task]["conf_threshold"])
        if self.current_bgr is not None:
            self._run_inference()

    def _open_image(self):
        file_path = filedialog.askopenfilename(
            title="Pilih Citra Uji",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if not file_path:
            return

        data = np.fromfile(file_path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Error", "Gagal membaca berkas citra.")
            return

        self.current_bgr = img
        self.lbl_file.config(text=f"Berkas: {Path(file_path).name} ({img.shape[1]}x{img.shape[0]})")
        self._run_inference()

    def _display_bgr_on_label(self, bgr_img: np.ndarray, widget: ttk.Label, max_w: int = 385, max_h: int = 470):
        # Ikuti ukuran panel yang sebenarnya (kalau sudah tampil), fallback ke ukuran default x skala layar
        self.root.update_idletasks()
        cur_w, cur_h = widget.winfo_width(), widget.winfo_height()
        max_w = cur_w - 8 if cur_w > 50 else int(max_w * self.ui_scale)
        max_h = cur_h - 8 if cur_h > 50 else int(max_h * self.ui_scale)
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(max_w / max(1, w), max_h / max(1, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        tk_img = ImageTk.PhotoImage(Image.fromarray(resized))
        widget.config(image=tk_img, text="")
        widget.image = tk_img

    def _run_inference(self):
        if self.current_bgr is None:
            messagebox.showinfo("Info", "Silakan pilih citra terlebih dahulu.")
            return

        task = self.task_var.get()
        method = self.method_var.get()
        img = self.current_bgr

        if method == "classical":
            recognizer = self.rps_classical if task == "rps" else self.cards_classical
            # Ukur murni preprocessing + ekstraksi fitur + klasifikasi (tanpa visualisasi GUI)
            t0 = time.perf_counter()
            res = recognizer.predict(img, build_visuals=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Bangun visualisasi antara untuk tampilan GUI
            vis_res = recognizer.predict(img, build_visuals=True)
            inter_bgr = vis_res["intermediate_image"]
            out_bgr = draw_prediction_box(img, res["bbox"], res["label"], res["confidence"], color=(220, 110, 0))
            label_text = res["label"]
            conf_text = f"{res['confidence']:.4f} ({res['confidence'] * 100:.1f}%)"
        else:
            detector = self.rps_yolo if task == "rps" else self.cards_yolo
            detector.conf_threshold = float(self.conf_var.get())

            t0 = time.perf_counter()
            res = detector.predict(img, draw_all=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            inter_bgr = make_info_placeholder([
                "Metode: Deep Learning (YOLO11n)",
                f"Input Resize: {self.yolo_cfg[task]['imgsz']}x{self.yolo_cfg[task]['imgsz']}",
                f"Conf Threshold: {detector.conf_threshold:.2f}",
                f"IoU Threshold: {detector.iou_threshold:.2f}",
                f"Total Deteksi: {len(res['detections'])}",
            ])
            out_bgr = res["annotated_image"]
            label_text = res["label"]
            conf_text = f"{res['confidence']:.4f} ({res['confidence'] * 100:.1f}%)" if res["detected"] else "0.0000"

        self.lbl_pred.config(text=f"Prediksi Kelas: {label_text}")
        self.lbl_conf.config(text=f"Confidence: {conf_text}")
        self.lbl_time.config(text=f"Waktu Proses: {elapsed_ms:.2f} ms")

        self._display_bgr_on_label(img, self.panel_orig)
        self._display_bgr_on_label(inter_bgr, self.panel_inter)
        self._display_bgr_on_label(out_bgr, self.panel_out)

        # Simpan gabungan 3 panel untuk keperluan screenshot laporan
        target_h = 360
        panels = []
        for p in (img, inter_bgr, out_bgr):
            sc = target_h / p.shape[0]
            panels.append(cv2.resize(p, (int(round(p.shape[1] * sc)), target_h)))
        self.last_composite_bgr = np.hstack(panels)

    def _save_composite(self):
        if self.last_composite_bgr is None:
            messagebox.showinfo("Info", "Belum ada hasil pengenalan untuk disimpan.")
            return
        out_dir = Path("custom_test")
        out_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"hasil_{self.task_var.get()}_{self.method_var.get()}_{ts}.png"
        cv2.imwrite(str(out_path), self.last_composite_bgr)
        messagebox.showinfo("Tersimpan", f"Visualisasi hasil disimpan ke:\n{out_path}")

    # =========================================================================
    # TAB 2: REAL-TIME WEBCAM (BONUS 15 POIN)
    # =========================================================================
    def _build_webcam_tab(self):
        top = ttk.LabelFrame(self.tab_webcam, text="Kontrol Kamera Real-Time (YOLO)", padding=10)
        top.pack(fill=tk.X, padx=8, pady=6)

        ttk.Label(top, text="Permasalahan:").grid(row=0, column=0, padx=4)
        self.cam_task_var = tk.StringVar(value="rps")
        ttk.Combobox(
            top,
            textvariable=self.cam_task_var,
            state="readonly",
            width=24,
            values=["rps", "cards"],
        ).grid(row=0, column=1, padx=4)

        ttk.Label(top, text="Index Kamera:").grid(row=0, column=2, padx=(12, 4))
        self.cam_idx_var = tk.IntVar(value=0)
        ttk.Spinbox(top, from_=0, to=4, textvariable=self.cam_idx_var, width=4).grid(row=0, column=3, padx=4)

        ttk.Label(top, text="Conf Threshold:").grid(row=0, column=4, padx=(12, 4))
        self.cam_conf_var = tk.DoubleVar(value=0.35)
        ttk.Spinbox(top, from_=0.10, to=0.90, increment=0.05, textvariable=self.cam_conf_var, width=6).grid(row=0, column=5, padx=4)

        self.btn_cam_start = ttk.Button(top, text="Mulai Kamera", command=self._start_webcam)
        self.btn_cam_start.grid(row=0, column=6, padx=8)

        self.btn_cam_stop = ttk.Button(top, text="Stop Kamera", command=self._stop_webcam, state=tk.DISABLED)
        self.btn_cam_stop.grid(row=0, column=7, padx=4)

        ttk.Button(top, text="Ambil Snapshot", command=self._snap_webcam).grid(row=0, column=8, padx=8)

        # kondisi uji (mis. "redup", "miring45", "jauh") ikut jadi nama file snapshot, memudahkan dokumentasi bonus
        ttk.Label(top, text="Kondisi uji:").grid(row=1, column=0, padx=4, pady=(8, 0), sticky="e")
        self.cam_cond_var = tk.StringVar(value="normal")
        ttk.Entry(top, textvariable=self.cam_cond_var, width=26).grid(row=1, column=1, padx=4, pady=(8, 0), sticky="w")

        self.lbl_cam_status = ttk.Label(
            self.tab_webcam,
            text="Status Kamera: Nonaktif | Tekan 'Mulai Kamera' untuk deteksi real-time",
            font=("Segoe UI", 10, "bold"),
        )
        self.lbl_cam_status.pack(pady=4)

        cam_box = ttk.LabelFrame(self.tab_webcam, text="Tampilan Kamera Real-Time", padding=6)
        cam_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)
        self.lbl_cam_feed = ttk.Label(cam_box, text="Kamera belum aktif", anchor="center")
        self.lbl_cam_feed.pack(fill=tk.BOTH, expand=True)

    def _start_webcam(self):
        if self.webcam_running:
            return
        cam_idx = int(self.cam_idx_var.get())
        self.cap = cv2.VideoCapture(cam_idx)
        if not self.cap.isOpened():
            messagebox.showerror("Error Kamera", f"Tidak dapat membuka kamera index {cam_idx}.")
            self.cap = None
            return

        self.webcam_running = True
        self.btn_cam_start.config(state=tk.DISABLED)
        self.btn_cam_stop.config(state=tk.NORMAL)
        self._update_webcam_frame()

    def _stop_webcam(self):
        self.webcam_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_cam_start.config(state=tk.NORMAL)
        self.btn_cam_stop.config(state=tk.DISABLED)
        self.lbl_cam_status.config(text="Status Kamera: Dihentikan")

    def _update_webcam_frame(self):
        if not self.webcam_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if ret:
            raw = frame.copy()  # disalin sebelum inferensi agar snapshot mentah bebas dari bbox/HUD
            task = self.cam_task_var.get()
            detector = self.rps_yolo if task == "rps" else self.cards_yolo
            detector.conf_threshold = float(self.cam_conf_var.get())

            t0 = time.perf_counter()
            # draw_all=True agar seluruh kartu remi / objek dalam frame terdeteksi
            res = detector.predict(frame, draw_all=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(1e-3, elapsed_ms)

            annotated = res["annotated_image"]
            hud = f"Mode: {task.upper()} | Objek: {len(res['detections'])} | Inferensi: {elapsed_ms:.1f} ms ({fps:.1f} FPS)"
            cv2.putText(annotated, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

            self.last_webcam_frame = annotated
            self.last_webcam_raw = raw
            self.lbl_cam_status.config(text=f"Status: Aktif | {hud}")
            self._display_bgr_on_label(annotated, self.lbl_cam_feed, max_w=960, max_h=540)

        self.root.after(15, self._update_webcam_frame)

    def _snap_webcam(self):
        if self.last_webcam_frame is None:
            messagebox.showinfo("Info", "Belum ada frame kamera yang ditangkap.")
            return
        task = self.cam_task_var.get()
        out_dir = Path("custom_test") / "realtime" / task
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        # nama kondisi dibersihkan supaya aman sebagai nama file
        cond = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.cam_cond_var.get().strip()) or "normal"
        out_path = out_dir / f"realtime_{task}_{cond}_{ts}.png"
        cv2.imwrite(str(out_path), self.last_webcam_frame)
        # versi mentah (_raw) bisa dipindah ke custom_test/<task>/<label>/ untuk diuji juga dengan metode klasik
        if self.last_webcam_raw is not None:
            cv2.imwrite(str(out_dir / f"realtime_{task}_{cond}_{ts}_raw.png"), self.last_webcam_raw)
        messagebox.showinfo("Snapshot Tersimpan", f"Frame real-time disimpan ke:\n{out_path}")

    def _on_close(self):
        self._stop_webcam()
        self.root.destroy()


def enable_dpi_awareness():
    # Tanpa ini Windows meregangkan jendela di layar HiDPI sehingga teks dan citra buram
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def main():
    enable_dpi_awareness()
    root = tk.Tk()
    ObjectRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()