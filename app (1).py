import streamlit as st
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from fpdf import FPDF
import io
import os

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="Erişilebilir Harita Aracı", page_icon="🌍", layout="wide")

# --- BAŞLIK VE BİLGİLENDİRME (POP-UP KUTUSU) ---
st.title("🌍 Erişilebilir Harita Aracı: Renk ve Kontur Optimizasyonu")

with st.expander("ℹ️ Uygulama Hakkında, Yasal Uyarı ve İletişim", expanded=True):
    st.info("""
    **🎯 Amaç:** Bu araç, coğrafi haritaları ve görselleri renk görme eksikliği yaşayan bireyler için daha anlaşılır ve erişilebilir hale getirmek amacıyla geliştirilmiştir.
    
    **👨‍💻 Geliştirici Notu:** Bu proje, **Arş. Gör. Yusuf Mert Üstün** tarafından **Yapay Zeka** teknolojileri desteğiyle kodlanmıştır. 
    Yazılım henüz gelişim aşamasında olup, özellikle çok sayıda renk içeren karmaşık haritaların dönüşümünde bazı teknik eksiklikler veya iyileştirmeye açık alanlar barındırabilir.
    
    **🔓 Açık Kaynak:** Kodlar açık kaynaklıdır ve akademik/teknik katkılara açıktır.
    
    **📧 İletişim:** Düşünce, görüş ve geliştirme önerileriniz için lütfen iletişime geçiniz:
    [yusuf.ustun@marmara.edu.tr](mailto:yusuf.ustun@marmara.edu.tr)
    """)

# --- YARDIMCI FONKSİYONLAR ---
def safe_text(text):
    """PDF için Türkçe karakter temizliği"""
    replacements = {"ı": "i", "İ": "I", "ğ": "g", "Ğ": "G", "ü": "u", "Ü": "U", "ş": "s", "Ş": "S", "ö": "o", "Ö": "O", "ç": "c", "Ç": "C"}
    for search, replace in replacements.items(): text = text.replace(search, replace)
    return text

# --- 1. KENAR BELİRGİNLEŞTİRME (KONTUR) ---
def add_contours(image):
    """
    Renkler birbirine benzese bile sınırları korumak için
    görüntüye 'Siyah Kontur' (Stroke) ekler.
    """
    # Resmi griye çevirip kenarları bul
    gray = image.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    
    # Kenarları koyulaştır ve ters çevir (Beyaz zemin üzerine siyah çizgiler)
    edges = ImageOps.invert(edges)
    
    # Kenarları orijinal resimle harmanla (Multiply)
    image = image.convert("RGBA")
    edges = edges.convert("RGBA")
    
    # Harmanlama (Çizgileri resmin üzerine bindir)
    combined = Image.composite(Image.new("RGBA", image.size, (0,0,0,255)), image, ImageOps.invert(edges.convert("L")))
    return combined.convert("RGB")

# --- 2. ANA ALGORİTMA: LMS DALTONİZASYON (BİLİMSEL STANDART) ---
def daltonize_image(image, deficiency_type):
    """
    Görüntüyü LMS renk uzayına çevirir, renk körlüğü simülasyonu yapar
    ve kayıp renk bilgisini (Hata) görünür spektruma kaydırır.
    """
    image = image.convert('RGBA')
    img_array = np.array(image).astype(float)
    
    rgb = img_array[:, :, :3]
    alpha = img_array[:, :, 3]

    # Renk Körlüğü Matrisleri
    deut_matrix = np.array([[1, 0, 0], [0.494207, 0, 1.24827], [0, 0, 1]])
    prot_matrix = np.array([[0, 2.02344, -2.52581], [0, 1, 0], [0, 0, 1]])
    trit_matrix = np.array([[1, 0, 0], [0, 1, 0], [-0.395913, 0.801109, 0]])

    if deficiency_type == 'Deuteranopia (Kırmızı-Yeşil)':
        sim_matrix = deut_matrix
    elif deficiency_type == 'Protanopia (Kırmızı Eksikliği)':
        sim_matrix = prot_matrix
    else:
        sim_matrix = trit_matrix

    # RGB -> LMS Dönüşümü
    LMS_matrix = np.array([[17.8824, 43.5161, 4.11935], 
                           [3.45565, 27.1554, 3.86714], 
                           [0.0299566, 0.184309, 1.46709]])
    IRS_matrix = np.linalg.inv(LMS_matrix)

    h, w, c = rgb.shape
    flat_rgb = rgb.reshape(-1, 3).T
    
    LMS = np.dot(LMS_matrix, flat_rgb)
    sim_LMS = np.dot(sim_matrix, LMS)
    sim_RGB = np.dot(IRS_matrix, sim_LMS)
    
    error = (flat_rgb - sim_RGB)
    
    # Renk Kaydırma (Shift)
    shift_vector = np.array([[0, 0, 0], [0.7, 1, 0], [0.7, 0, 1]])
    correction = np.dot(shift_vector, error)
    
    final_flat = flat_rgb + correction
    final_flat = np.clip(final_flat, 0, 255)
    
    final_rgb = final_flat.T.reshape(h, w, 3)
    final_rgba = np.dstack((final_rgb, alpha)).astype(np.uint8)
    
    return Image.fromarray(final_rgba)

# --- PDF RAPORU ---
def create_report(original, corrected):
    pdf = FPDF()
    pdf.add_page()
    
    font_path = "tr_font.ttf"
    if os.path.exists(font_path):
        pdf.add_font('TrFont', '', font_path, uni=True)
        pdf.set_font('TrFont', '', 14)
        def txt(s): return s
    else:
        pdf.set_font('Arial', '', 14)
        def txt(s): return safe_text(s)

    pdf.cell(0, 10, txt("ERİŞİLEBİLİR HARİTA ANALİZ RAPORU"), ln=True, align='C')
    pdf.ln(5)
    
    original.save("temp_1.png")
    corrected.save("temp_2.png")
    
    w = 85
    margin = 10
    h_img = w * (original.size[1]/original.size[0])
    
    y = pdf.get_y()
    pdf.image("temp_1.png", x=margin, y=y, w=w)
    pdf.image("temp_2.png", x=margin*2 + w, y=y, w=w)
    
    pdf.ln(h_img + 2)
    pdf.set_font_size(10)
    pdf.cell(w, 5, txt("Orijinal Harita"), align='C')
    pdf.cell(margin, 5, "")
    pdf.cell(w, 5, txt("Erişilebilir Harita (Revize)"), align='C')

    if os.path.exists("temp_1.png"): os.remove("temp_1.png")
    if os.path.exists("temp_2.png"): os.remove("temp_2.png")
    
    return pdf.output(dest='S').encode('latin-1', 'replace')

# --- ARAYÜZ (GÖVDE) ---
col_input, col_settings = st.columns([2, 1])

with col_settings:
    st.subheader("⚙️ Ayarlar")
    deficiency = st.selectbox(
        "Renk Körlüğü Türü",
        ["Deuteranopia (Kırmızı-Yeşil)", "Protanopia (Kırmızı Eksikliği)", "Tritanopia (Mavi Eksikliği)"]
    )
    use_contours = st.checkbox("Sınır Çizgilerini Güçlendir", value=True, help="Renkler karışsa bile sınırları siyah çizgiyle ayırır.")

with col_input:
    uploaded_file = st.file_uploader("Harita Yükle (PNG/JPG)", type=["png", "jpg", "jpeg"])

if uploaded_file:
    original = Image.open(uploaded_file)
    
    if st.button("Haritayı Dönüştür", type="primary"):
        with st.spinner("Görüntü işleniyor ve optimize ediliyor..."):
            
            # 1. Bilimsel Dönüşüm
            result_img = daltonize_image(original, deficiency)
            
            # 2. Kontur Ekleme (İsteğe Bağlı)
            if use_contours:
                result_img = add_contours(result_img)
            
            # Yan Yana Gösterim
            c1, c2 = st.columns(2)
            c1.image(original, caption="Orijinal", use_column_width=True)
            c2.image(result_img, caption="Erişilebilir Sonuç", use_column_width=True)
            
            # İndirme Butonları
            st.divider()
            col_d1, col_d2 = st.columns(2)
            
            pdf_bytes = create_report(original, result_img)
            col_d1.download_button("📄 Rapor İndir (PDF)", pdf_bytes, "Erisilebilir_Harita_Raporu.pdf", "application/pdf")
            
            buf = io.BytesIO()
            result_img.save(buf, format="PNG")
            col_d2.download_button("🖼️ Görsel İndir (PNG)", buf.getvalue(), "Erisilebilir_Harita.png", "image/png")