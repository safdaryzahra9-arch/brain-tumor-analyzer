import matplotlib.pyplot as plt
from PIL import Image
import streamlit as st

from src.analyzer import analyze_mri_image

st.set_page_config(
    page_title="تحلیلگر هوشمند تصویر MRI مغز",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            padding: 24px;
            border-radius: 14px;
            color: white;
            margin-bottom: 20px;
        }
        .disclaimer-box {
            background-color: #fef3c7;
            border-right: 5px solid #d97706;
            padding: 14px 18px;
            border-radius: 8px;
            color: #78350f;
            font-size: 0.92rem;
            margin-top: 24px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="main-header">
        <h2 style="margin:0 0 8px 0;">🧠 سامانه هوشمند تحلیل تصویر MRI مغز</h2>
        <p style="margin:0; opacity:0.9;">
            آپلود اسکن MRI، برآورد نوع تومور، اندازه تقریبی ناحیه و نمایش نقشه حرارتی تحلیل
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("تنظیمات تحلیل")
    pixel_spacing = st.slider(
        "مقیاس تقریبی هر پیکسل (mm / pixel)",
        min_value=0.2,
        max_value=1.5,
        value=0.5,
        step=0.1,
    )
    st.info(
        "این نسخه به صورت **دمو** آماده شده تا بلافاصله اجرا و تست شود. "
        "در گام بعدی می‌توانید مدل آموزش‌دیده خود را جایگزین تابع تحلیل کنید."
    )

uploaded_file = st.file_uploader(
    "تصویر MRI مغز را اینجا بکشید یا انتخاب کنید (JPG, PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    with st.spinner("در حال پردازش تصویر MRI..."):
        result = analyze_mri_image(image, pixel_spacing_mm=pixel_spacing)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("نتیجه پیش‌بینی", result["predicted_class"])
    col2.metric("درصد اطمینان مدل", f"{result['confidence']}%")
    col3.metric("مساحت تخمینی", f"{result['area_mm2']} mm²", f"{result['area_pixels']} px")
    col4.metric("درصد درگیری اسکن", f"{result['brain_involvement_pct']}%")

    st.divider()

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.subheader("تصویر اصلی MRI")
        st.image(image, use_container_width=True)

    with img_col2:
        st.subheader("نقشه حرارتی و محدوده ناحیه")
        st.image(result["overlay_image"], use_container_width=True)

    st.subheader("احتمال هر کلاس در تحلیل")
    labels = list(result["probabilities"].keys())
    values = list(result["probabilities"].values())

    fig, ax = plt.subplots(figsize=(8, 3.2))
    bars = ax.barh(labels, values)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    ax.invert_yaxis()
    for bar, val in zip(bars, values):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val}%", va="center")
    plt.tight_layout()
    st.pyplot(fig)

else:
    st.success("برای شروع، یک تصویر MRI (فرمت JPG یا PNG) در باکس بالا آپلود کنید.")

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>توجه علمی و آموزشی:</strong> این سامانه صرفاً برای اهداف آموزشی، پژوهشی و نمایشی در درس داده‌کاوی طراحی شده است و به هیچ عنوان جایگزین تشخیص قطعی پزشک یا رادیولوژیست نیست.
    </div>
    """,
    unsafe_allow_html=True,
)
