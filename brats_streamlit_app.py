import os
import glob
import tempfile
import urllib.request
import numpy as np
import pandas as pd
import nibabel as nib
import scipy.ndimage as ndimage
import matplotlib.pyplot as plt
from skimage import measure
import plotly.graph_objects as go
import torch
import streamlit as st

from monai.networks.nets import UNet
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ConcatItemsd, NormalizeIntensityd, EnsureTyped
)
from monai.inferers import sliding_window_inference

st.set_page_config(
    page_title="3D ResUNet BraTS2021 Klinik Karar Destek Sistemi",
    page_icon="🧠",
    layout="wide"
)

# 1. DİNAMİK MODEL VE HASTA KLASÖRÜ YOLU (HEM YEREL HEM BULUT UYUMLU)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_MODEL_PATH = os.path.join(BASE_DIR, "final_3d_resunet_WT_TC_ET.pth")
DRIVE_MODEL_PATH = "/content/drive/MyDrive/BraTS_3D_ResUNet/final_3d_resunet_WT_TC_ET.pth"

# GitHub Release üzerinden otomatik model indirme bağlantısı
MODEL_URL = "https://github.com/engineer422/brats2021-3d-resunet/releases/download/v1.0/final_3d_resunet_WT_TC_ET.pth"

STRUCT_26 = ndimage.generate_binary_structure(rank=3, connectivity=3)

def resolve_model_path():
    # Daha önce yarım/HTML (1 MB'tan küçük) bir dosya indiyse temizle
    if os.path.exists(LOCAL_MODEL_PATH) and os.path.getsize(LOCAL_MODEL_PATH) < 1_000_000:
        os.remove(LOCAL_MODEL_PATH)

    if os.path.exists(LOCAL_MODEL_PATH):
        return LOCAL_MODEL_PATH
    if os.path.exists(DRIVE_MODEL_PATH):
        return DRIVE_MODEL_PATH
    if MODEL_URL:
        with st.spinner("Model ağırlıkları bulut sunucusundan indiriliyor (ilk açılışta bir kez yapılır)..."):
            urllib.request.urlretrieve(MODEL_URL, LOCAL_MODEL_PATH)
        if os.path.getsize(LOCAL_MODEL_PATH) < 1_000_000:
            os.remove(LOCAL_MODEL_PATH)
            st.error("İndirilen model dosyası geçersiz. Lütfen GitHub Release etiket adını (v1.0) ve sürümün yayınlandığını kontrol edin.")
            st.stop()
        return LOCAL_MODEL_PATH
    return None

def find_patient_folders():
    """Bulunduğu dizindeki sample_patients / test_hastalari / Drive dizinlerini otomatik tarar."""
    candidate_roots = [
        os.path.join(BASE_DIR, "sample_patients"),
        os.path.join(BASE_DIR, "test_hastalari"),
        BASE_DIR,
        "/content/dataset/BraTS2021_Training_Data",
        "/content/dataset",
        "/content/drive/MyDrive/BraTS2021_Training_Data",
    ]
    found_patients = {}
    for root in candidate_roots:
        if not os.path.isdir(root):
            continue
        for p_dir in sorted(glob.glob(os.path.join(root, "BraTS2021_*"))):
            if os.path.isdir(p_dir):
                pid = os.path.basename(p_dir)
                has_all = all(len(glob.glob(os.path.join(p_dir, f"*_{m}.nii.gz"))) > 0 for m in ["flair", "t1", "t1ce", "t2"])
                if has_all and pid not in found_patients:
                    found_patients[pid] = p_dir
        if found_patients:
            break
    return found_patients

@st.cache_resource
def load_segmentation_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=3,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2
    ).to(device)
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, device

@st.cache_resource
def get_transforms(with_seg=False):
    keys = ["flair", "t1", "t1ce", "t2", "seg"] if with_seg else ["flair", "t1", "t1ce", "t2"]
    modes = ("bilinear", "bilinear", "bilinear", "bilinear", "nearest") if with_seg else ("bilinear", "bilinear", "bilinear", "bilinear")
    return Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=(1.0, 1.0, 1.0), mode=modes),
        ConcatItemsd(keys=["flair", "t1", "t1ce", "t2"], name="image", dim=0),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        EnsureTyped(keys=["image", "seg"] if with_seg else ["image"])
    ])

def filter_10(mask, min_size=10):
    labeled, n = ndimage.label(mask, structure=STRUCT_26)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndimage.sum(mask, labeled, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= min_size]
    return np.isin(labeled, keep)

def apply_postprocessing(probs, method="Probability_HF", th=0.50, min_size=10):
    raw_wt = probs[0] >= th
    raw_tc = probs[1] >= th
    raw_et = probs[2] >= th

    if method == "Ham Çıktı (Filtresiz)":
        return np.stack([raw_wt, raw_tc, raw_et], axis=0)

    wt_f = filter_10(raw_wt, min_size=min_size)
    tc_f = filter_10(raw_tc, min_size=min_size)
    et_f = filter_10(raw_et, min_size=min_size)

    if method == "10-Voksel (Hiyerarşisiz)":
        return np.stack([wt_f, tc_f, et_f], axis=0)

    tc_final = tc_f | et_f
    wt_final = wt_f | tc_final
    return np.stack([wt_final, tc_final, et_f], axis=0)

def compute_dice(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    return round(float(2.0 * inter / denom), 4) if denom > 0 else 1.0

def render_multiplanar_view(base_vol, mask_3ch, x_idx, y_idx, z_idx, modality_name):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0e1117")
    planes = [
        ("Aksiyel (Z)", base_vol[:, :, z_idx], mask_3ch[:, :, :, z_idx]),
        ("Koronal (Y)", base_vol[:, y_idx, :], mask_3ch[:, :, y_idx, :]),
        ("Sagital (X)", base_vol[x_idx, :, :], mask_3ch[:, x_idx, :, :])
    ]
    overlay_cfg = [
        (0, "#22c55e", 0.35),
        (1, "#f97316", 0.55),
        (2, "#ef4444", 0.85)
    ]

    for ax, (title, img_2d, m_2d) in zip(axes, planes):
        ax.imshow(np.rot90(img_2d), cmap="gray")
        for ch, col, alpha in overlay_cfg:
            sl = np.rot90(m_2d[ch])
            if sl.sum() > 0:
                ax.imshow(
                    np.ma.masked_where(~sl, sl),
                    cmap=plt.matplotlib.colors.ListedColormap([col]),
                    alpha=alpha
                )
        ax.set_title(f"{title} — {modality_name}", color="white", fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    return fig

def build_3d_plot(mask_3ch, show_wt=True, show_tc=True, show_et=True):
    fig = go.Figure()
    mesh_cfg = [
        (show_wt, mask_3ch[0], "WT (Tüm Tümör)", "rgba(34, 197, 94, 0.22)"),
        (show_tc, mask_3ch[1], "TC (Tümör Çekirdeği)", "rgba(249, 115, 22, 0.55)"),
        (show_et, mask_3ch[2], "ET (Aktif Tümör)", "rgba(239, 68, 68, 0.85)")
    ]
    for enabled, mask, name, color in mesh_cfg:
        if not enabled or mask.sum() < 10:
            continue
        verts, faces, _, _ = measure.marching_cubes(mask.astype(np.uint8), level=0.5, step_size=2)
        fig.add_trace(go.Mesh3d(
            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color=color, name=name, showlegend=True, flatshading=True
        ))
    fig.update_layout(
        title="3B Tümör Yüzey Rekonstrüksiyonu (ET ⊆ TC ⊆ WT)",
        paper_bgcolor="#0e1117",
        font=dict(color="white"),
        scene=dict(
            xaxis=dict(title="X (mm)", backgroundcolor="#1f2937"),
            yaxis=dict(title="Y (mm)", backgroundcolor="#1f2937"),
            zaxis=dict(title="Z (mm)", backgroundcolor="#1f2937"),
            aspectmode="data"
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    return fig

# ARAYÜZ BAŞLIĞI
st.title("🧠 3B Residual U-Net Beyin Tümörü Segmentasyon ve Hacim Analiz Sistemi")
st.caption("BraTS2021 Klinik Karar Destek Prototipi | Varsayılan Kilitli Yapılandırma: Probability_HF (Eşik=0.50, Min=10 Voksel, 26-Komşuluk)")

model_path = resolve_model_path()
if not model_path:
    st.error(f"Model dosyası bulunamadı! Lütfen 'final_3d_resunet_WT_TC_ET.pth' dosyasını şu klasöre koyun: {BASE_DIR}")
    st.stop()

model, device = load_segmentation_model(model_path)
patient_map = find_patient_folders()

with st.sidebar:
    st.header("1️⃣ Hasta Seçimi")
    st.info(f"Aktif Donanım: **{device.type.upper()}** | Hazır Hasta: **{len(patient_map)}**")

    modes = ["Hazır Örnek Hastalardan Seç", "Kendi NIfTI Dosyanı Yükle (4 Modalite)"]
    default_idx = 0 if len(patient_map) > 0 else 1
    input_mode = st.radio("Veri Kaynağı", modes, index=default_idx)

    selected_pid = None
    uploaded_files = {}

    if input_mode == "Hazır Örnek Hastalardan Seç":
        if len(patient_map) > 0:
            selected_pid = st.selectbox("Hasta ID Seçin (Seçtiğiniz an analiz başlar)", list(patient_map.keys()), index=0)
        else:
            st.warning(f"'{os.path.join(BASE_DIR, 'sample_patients')}' klasöründe henüz örnek hasta yok. Dosya yükleme modunu kullanabilir veya klasöre BraTS2021_XXXXX klasörleri ekleyebilirsiniz.")
    else:
        uploaded_files["flair"] = st.file_uploader("FLAIR (.nii.gz)", type=["gz", "nii"])
        uploaded_files["t1"] = st.file_uploader("T1 (.nii.gz)", type=["gz", "nii"])
        uploaded_files["t1ce"] = st.file_uploader("T1ce (.nii.gz)", type=["gz", "nii"])
        uploaded_files["t2"] = st.file_uploader("T2 (.nii.gz)", type=["gz", "nii"])
        uploaded_files["seg"] = st.file_uploader("Referans Maske - Opsiyonel (_seg.nii.gz)", type=["gz", "nii"])

    st.divider()
    st.header("2️⃣ Son İşleme ve Görüntü Ayarları")
    pp_method = st.selectbox(
        "Son İşleme Yöntemi",
        ["Probability_HF (Kilitli Nihai)", "10-Voksel (Hiyerarşisiz)", "Ham Çıktı (Filtresiz)"],
        index=0
    )
    prob_th = st.slider("Olasılık Eşiği", 0.30, 0.80, 0.50, 0.05)
    min_vox = st.number_input("Minimum Bileşen Boyutu (Voksel)", min_value=1, max_value=100, value=10, step=1)
    display_mod = st.selectbox("Arka Plan MR Modalitesi", ["FLAIR", "T1ce", "T2", "T1"], index=0)

# HASTA DEĞİŞTİĞİNDE VEYA DOSYALAR YÜKLENDİĞİNDE OTOMATİK ÇALIŞTIRMA
paths = {}
patient_label = None
run_key = None

if input_mode == "Hazır Örnek Hastalardan Seç" and selected_pid:
    p_dir = patient_map[selected_pid]
    for mod in ["flair", "t1", "t1ce", "t2"]:
        matches = glob.glob(os.path.join(p_dir, f"*_{mod}.nii.gz"))
        if matches:
            paths[mod] = matches[0]
    seg_matches = glob.glob(os.path.join(p_dir, "*_seg.nii.gz"))
    if seg_matches:
        paths["seg"] = seg_matches[0]
    patient_label = selected_pid
    run_key = f"preset_{selected_pid}"

elif input_mode == "Kendi NIfTI Dosyanı Yükle (4 Modalite)":
    if all(uploaded_files.get(k) is not None for k in ["flair", "t1", "t1ce", "t2"]):
        patient_label = uploaded_files["flair"].name.split("_flair")[0]
        run_key = f"upload_{patient_label}_{uploaded_files['flair'].size}"
        if st.session_state.get("last_run_key") != run_key:
            tmp_dir = tempfile.mkdtemp()
            for k in ["flair", "t1", "t1ce", "t2"]:
                out_p = os.path.join(tmp_dir, f"{k}.nii.gz")
                with open(out_p, "wb") as f:
                    f.write(uploaded_files[k].getbuffer())
                paths[k] = out_p
            if uploaded_files.get("seg") is not None:
                out_seg = os.path.join(tmp_dir, "seg.nii.gz")
                with open(out_seg, "wb") as f:
                    f.write(uploaded_files["seg"].getbuffer())
                paths["seg"] = out_seg
    else:
        st.info("👈 Sol menüden hazır bir hasta seçin veya 4 MR modalitesini yükleyin.")

if run_key and st.session_state.get("last_run_key") != run_key and len(paths) >= 4:
    has_seg = "seg" in paths
    infer_transforms = get_transforms(with_seg=has_seg)
    with st.spinner(f"🔄 {patient_label} için 3B Sliding Window çıkarımı yapılıyor..."):
        sample = infer_transforms(paths)
        img_tensor = sample["image"].unsqueeze(0).to(device)
        vols = {
            "FLAIR": sample["image"][0].numpy(),
            "T1": sample["image"][1].numpy(),
            "T1ce": sample["image"][2].numpy(),
            "T2": sample["image"][3].numpy()
        }
        gt_masks = None
        if has_seg:
            seg_np = sample["seg"][0].numpy().astype(np.uint8)
            gt_masks = (
                np.isin(seg_np, [1, 2, 4]),
                np.isin(seg_np, [1, 4]),
                (seg_np == 4)
            )

        with torch.inference_mode():
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = sliding_window_inference(
                    inputs=img_tensor, roi_size=(96, 96, 96), sw_batch_size=1,
                    predictor=model, overlap=0.25, mode="gaussian"
                )
            probs = torch.sigmoid(logits[0]).cpu().numpy()

        st.session_state["vols"] = vols
        st.session_state["probs"] = probs
        st.session_state["gt_masks"] = gt_masks
        st.session_state["patient_label"] = patient_label
        st.session_state["last_run_key"] = run_key

if "probs" in st.session_state and st.session_state.get("last_run_key") == run_key:
    vols = st.session_state["vols"]
    probs = st.session_state["probs"]
    gt_masks = st.session_state.get("gt_masks")
    patient_label = st.session_state["patient_label"]

    clean_method_name = pp_method.replace(" (Kilitli Nihai)", "")
    active_mask = apply_postprocessing(probs, method=clean_method_name, th=prob_th, min_size=int(min_vox))

    et_not_tc = int(np.logical_and(active_mask[2], ~active_mask[1]).sum())
    tc_not_wt = int(np.logical_and(active_mask[1], ~active_mask[0]).sum())
    ihlal = et_not_tc + tc_not_wt

    if ihlal == 0:
        st.success(f"✅ Hasta: **{patient_label}** | Yöntem: **{pp_method}** | Anatomik Hiyerarşi İhlali (ET ⊆ TC ⊆ WT): **0 voksel (Tam Uyumlu)**")
    else:
        st.warning(f"⚠️ Hasta: **{patient_label}** | Yöntem: **{pp_method}** | Anatomik Hiyerarşi İhlali: **{ihlal} voksel** (ET⊄TC: {et_not_tc}, TC⊄WT: {tc_not_wt})")

    c1, c2, c3, c4 = st.columns(4)
    wt_ml = round(int(active_mask[0].sum()) / 1000.0, 2)
    tc_ml = round(int(active_mask[1].sum()) / 1000.0, 2)
    et_ml = round(int(active_mask[2].sum()) / 1000.0, 2)
    et_ratio = round((et_ml / wt_ml * 100), 1) if wt_ml > 0 else 0.0

    c1.metric("WT (Tüm Tümör)", f"{wt_ml} mL")
    c2.metric("TC (Tümör Çekirdeği)", f"{tc_ml} mL")
    c3.metric("ET (Aktif Tümör)", f"{et_ml} mL")
    c4.metric("Aktif Tümör Oranı (ET/WT)", f"%{et_ratio}")

    report_rows = []
    region_meta = [
        ("WT (Tüm Tümör)", active_mask[0], gt_masks[0] if gt_masks else None),
        ("TC (Tümör Çekirdeği)", active_mask[1], gt_masks[1] if gt_masks else None),
        ("ET (Aktif Tümör)", active_mask[2], gt_masks[2] if gt_masks else None),
    ]
    for r_name, r_mask, r_gt in region_meta:
        vox = int(r_mask.sum())
        _, n_cc = ndimage.label(r_mask, structure=STRUCT_26)
        row = {
            "Tümör Bölgesi": r_name,
            "Voksel Sayısı": vox,
            "Hacim (mL / cm³)": round(vox / 1000.0, 3),
            "Bağlantılı Odak Sayısı": int(n_cc),
        }
        if r_gt is not None:
            row["Dice Benzerlik Skoru"] = compute_dice(r_mask, r_gt)
        report_rows.append(row)
    st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)

    brats_seg = np.zeros(active_mask.shape[1:], dtype=np.uint8)
    brats_seg[active_mask[0]] = 2
    brats_seg[active_mask[1]] = 1
    brats_seg[active_mask[2]] = 4
    tmp_nii = os.path.join(tempfile.gettempdir(), f"{patient_label}_{clean_method_name}_seg.nii.gz")
    nib.save(nib.Nifti1Image(brats_seg, affine=np.eye(4)), tmp_nii)
    with open(tmp_nii, "rb") as f:
        st.download_button(
            label="📥 Segmentasyon Maskesini İndir (.nii.gz)",
            data=f.read(),
            file_name=f"{patient_label}_Probability_HF_seg.nii.gz",
            mime="application/gzip"
        )

    st.divider()
    st.subheader("📐 Çok Düzlemli (Multi-Planar) MR ve Segmentasyon Görünümü")
    base_vol = vols[display_mod]
    shape = base_vol.shape

    if active_mask[0].sum() > 0:
        coords = np.argwhere(active_mask[0])
        def_x, def_y, def_z = coords.mean(axis=0).astype(int)
    else:
        def_x, def_y, def_z = shape[0] // 2, shape[1] // 2, shape[2] // 2

    s1, s2, s3 = st.columns(3)
    z_slice = s1.slider("Aksiyel Kesit (Z)", 0, shape[2] - 1, int(def_z))
    y_slice = s2.slider("Koronal Kesit (Y)", 0, shape[1] - 1, int(def_y))
    x_slice = s3.slider("Sagital Kesit (X)", 0, shape[0] - 1, int(def_x))

    fig_2d = render_multiplanar_view(base_vol, active_mask, x_slice, y_slice, z_slice, display_mod)
    st.pyplot(fig_2d)

    st.divider()
    st.subheader("🧊 Etkileşimli 3B Tümör Yüzey Rekonstrüksiyonu")
    m1, m2, m3 = st.columns(3)
    show_wt = m1.checkbox("WT (Ödem Dahil) Göster", value=True)
    show_tc = m2.checkbox("TC (Çekirdek) Göster", value=True)
    show_et = m3.checkbox("ET (Aktif Tümör) Göster", value=True)

    fig_3d = build_3d_plot(active_mask, show_wt=show_wt, show_tc=show_tc, show_et=show_et)
    st.plotly_chart(fig_3d, use_container_width=True)
