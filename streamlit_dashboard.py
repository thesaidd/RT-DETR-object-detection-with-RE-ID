import streamlit as st
import os
import re
import pickle
import time
import numpy as np
from datetime import datetime
import pandas as pd
import cv2
from PIL import Image
import glob

# --- Configuration and Constants ---
# Vehicle class labels (detection kodundan alındı)
arac_etiketler = ["car", "truck"]
insan_etiketler = ["person"]
diger_etiketler = ["bicycle", "motorbike", "scooter"]
tum_istenen_etiketler = arac_etiketler + insan_etiketler + diger_etiketler

# Regex pattern for extracting vehicle ID from filename
VEHICLE_ID_PATTERN = re.compile(r'vehicle_(\d+)_')

# Color palette for vehicles (detection kodundan alındı)
def generate_colors(num_colors=100):
    colors = []
    for i in range(num_colors):
        hue = int(180 * i / num_colors)
        saturation = 255
        value = 200 + (i % 3) * 18
        
        hsv_color = np.array([[[hue, saturation, value]]], dtype=np.uint8)
        rgb_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2RGB)[0][0]
        colors.append(tuple(map(int, rgb_color)))
    return colors

COLOR_PALETTE = generate_colors()

# --- Functions ---

def find_vehicle_sessions():
    """
    Mevcut vehicle klasörlerini ve oturumlarını bulur
    Detection kodundaki otomatik klasör yapısına göre
    """
    sessions = []
    base_dir = "."
    
    # vehicle_XXX klasörlerini bul
    vehicle_dirs = [d for d in os.listdir(base_dir) 
                   if d.startswith("vehicle_") and os.path.isdir(d)]
    
    for vehicle_dir in vehicle_dirs:
        # PKL dosyalarını bul
        pkl_files = glob.glob(os.path.join(vehicle_dir, "vehicle_reid_*.pkl"))
        
        # Görüntü klasörlerini bul
        image_dirs = [d for d in os.listdir(vehicle_dir) 
                     if d.startswith("vehicle_images_") and 
                     os.path.isdir(os.path.join(vehicle_dir, d))]
        
        for pkl_file in pkl_files:
            # Session ID'yi çıkar
            basename = os.path.basename(pkl_file)
            session_match = re.search(r'vehicle_reid_(.+)\.pkl', basename)
            if session_match:
                session_id = session_match.group(1)
                
                # Corresponding image directory
                corresponding_image_dir = None
                for img_dir in image_dirs:
                    if session_id in img_dir:
                        corresponding_image_dir = os.path.join(vehicle_dir, img_dir)
                        break
                
                # Creation time
                creation_time = os.path.getctime(pkl_file)
                
                sessions.append({
                    'session_id': session_id,
                    'main_dir': vehicle_dir,
                    'pkl_file': pkl_file,
                    'image_dir': corresponding_image_dir,
                    'creation_time': creation_time,
                    'formatted_time': datetime.fromtimestamp(creation_time).strftime("%d/%m/%Y %H:%M:%S")
                })
    
    # En yeniden eskiye sırala
    sessions.sort(key=lambda x: x['creation_time'], reverse=True)
    return sessions

@st.cache_data(ttl=10)  # Cache for 10 seconds for real-time updates
def load_pkl_data(pkl_file_path):
    """PKL dosyasından araç galeri verilerini yükler"""
    if not os.path.exists(pkl_file_path):
        return None, f"PKL dosyası bulunamadı: {pkl_file_path}"
    
    try:
        with open(pkl_file_path, "rb") as f:
            data = pickle.load(f)
        return data, None
    except Exception as e:
        return None, f"PKL yükleme hatası: {str(e)}"

@st.cache_data(ttl=30)  # Cache for 30 seconds
def load_images_by_id(image_dir_path):
    """
    Görüntü dizinini tarar ve araç ID'lerine göre gruplar
    """
    if not image_dir_path or not os.path.isdir(image_dir_path):
        return {}

    vehicle_gallery = {}
    try:
        all_files = os.listdir(image_dir_path)
        
        for filename in all_files:
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                match = VEHICLE_ID_PATTERN.match(filename)
                if match:
                    vehicle_id = int(match.group(1))
                    full_path = os.path.join(image_dir_path, filename)
                    
                    if vehicle_id not in vehicle_gallery:
                        vehicle_gallery[vehicle_id] = []
                    vehicle_gallery[vehicle_id].append({
                        'path': full_path,
                        'filename': filename,
                        'timestamp': os.path.getmtime(full_path)
                    })
                
        # Sort images by timestamp for each vehicle
        for v_id in vehicle_gallery:
            vehicle_gallery[v_id].sort(key=lambda x: x['timestamp'], reverse=True)

        return vehicle_gallery
    except Exception as e:
        st.error(f"⚠️ Görüntü yükleme hatası: {e}")
        return {}

def get_vehicle_color(vehicle_id):
    """Araç ID'sine göre renk döndürür (detection kodundan)"""
    return COLOR_PALETTE[vehicle_id % len(COLOR_PALETTE)]

def format_timestamp(timestamp):
    """Timestamp'i okunabilir formata çevirir"""
    return datetime.fromtimestamp(timestamp).strftime("%d/%m/%Y %H:%M:%S")

def create_vehicle_dataframe(pkl_data, image_data):
    """Araç verilerini DataFrame formatında hazırlar"""
    vehicle_list = []
    
    if pkl_data and 'vehicle_gallery' in pkl_data:
        vehicle_gallery = pkl_data['vehicle_gallery']
        
        for vehicle_id, entry in vehicle_gallery.items():
            # PKL verisinden bilgileri al
            vehicle_class = entry.get('class', 'unknown')
            last_seen = entry.get('last_seen', 0)
            feature_count = len(entry.get('features', []))
            saved_images_pkl = len(entry.get('saved_images', []))
            last_position = entry.get('last_position', (0, 0))
            
            # Görüntü dosyalarından bilgileri al
            images_on_disk = len(image_data.get(vehicle_id, []))
            latest_image_time = None
            if vehicle_id in image_data and image_data[vehicle_id]:
                latest_image_time = max(img['timestamp'] for img in image_data[vehicle_id])
            
            vehicle_info = {
                'ID': vehicle_id,
                'Sınıf': vehicle_class.upper(),
                'Son Görülme (Frame)': last_seen,
                'Özellik Sayısı': feature_count,
                'PKL Görüntü': saved_images_pkl,
                'Disk Görüntü': images_on_disk,
                'Son Pozisyon X': round(last_position[0], 3) if last_position else 0,
                'Son Pozisyon Y': round(last_position[1], 3) if last_position else 0,
                'Son Görüntü Zamanı': format_timestamp(latest_image_time) if latest_image_time else 'N/A'
            }
            vehicle_list.append(vehicle_info)
    
    return pd.DataFrame(vehicle_list)

def get_session_stats(pkl_data, image_data):
    """Oturum istatistiklerini hesaplar"""
    stats = {
        'total_vehicles': 0,
        'total_images_disk': 0,
        'total_images_pkl': 0,
        'active_vehicles': 0,
        'current_frame': 0,
        'class_distribution': {}
    }
    
    if pkl_data:
        if 'vehicle_gallery' in pkl_data:
            vehicle_gallery = pkl_data['vehicle_gallery']
            stats['total_vehicles'] = len(vehicle_gallery)
            current_frame = pkl_data.get('frame_count', 0)
            stats['current_frame'] = current_frame
            
            for vehicle_id, entry in vehicle_gallery.items():
                # Aktif araçları say (son 30 frame içinde görülmüş)
                if current_frame - entry.get('last_seen', 0) <= 30:
                    stats['active_vehicles'] += 1
                
                # PKL'deki görüntü sayısı
                stats['total_images_pkl'] += len(entry.get('saved_images', []))
                
                # Sınıf dağılımı
                vehicle_class = entry.get('class', 'unknown')
                stats['class_distribution'][vehicle_class] = stats['class_distribution'].get(vehicle_class, 0) + 1
    
    # Diskteki görüntü sayısı
    stats['total_images_disk'] = sum(len(images) for images in image_data.values())
    
    return stats

# --- Streamlit Application ---

def main():
    """Ana Streamlit uygulaması"""
    st.set_page_config(
        page_title="Optimized Vehicle ReID Dashboard",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Header
    st.title("🚗 Optimize Edilmiş Araç Re-ID Sistemi Dashboard")
    st.markdown("**Real-time Vehicle Re-Identification System with Auto Session Management**")
    
    # Find all sessions
    sessions = find_vehicle_sessions()
    
    if not sessions:
        st.error("❌ Hiç vehicle oturumu bulunamadı. Lütfen önce detection sistemini çalıştırın.")
        st.info("Detection sistemi çalıştığında otomatik olarak `vehicle_XXX` klasörleri oluşturulacaktır.")
        return
    
    st.markdown("---")

    # Sidebar for session selection and controls
    with st.sidebar:
        st.header("⚙️ Oturum Seçimi")
        
        # Session selector
        session_options = []
        for session in sessions:
            label = f"📁 {session['main_dir']} ({session['formatted_time']})"
            session_options.append(label)
        
        if session_options:
            selected_session_idx = st.selectbox(
                "Oturum Seçin:",
                range(len(session_options)),
                format_func=lambda x: session_options[x],
                index=0  # En yeni oturum varsayılan
            )
            
            selected_session = sessions[selected_session_idx]
            
            # Session info
            st.success(f"✅ **Aktif Oturum:** {selected_session['session_id']}")
            st.write(f"📁 **Ana Klasör:** {selected_session['main_dir']}")
            st.write(f"📄 **PKL Dosyası:** {os.path.basename(selected_session['pkl_file'])}")
            
            if selected_session['image_dir']:
                st.write(f"📁 **Görüntü Klasörü:** {os.path.basename(selected_session['image_dir'])}")
            else:
                st.write("📁 **Görüntü Klasörü:** Bulunamadı")
        else:
            st.error("Oturum bulunamadı")
            return
        
        st.markdown("---")
        
        # Auto-refresh toggle
        auto_refresh = st.checkbox("🔄 Otomatik Yenileme (10 saniye)", value=True)
        
        if auto_refresh:
            st.write("🔴 **CANLI VERİ** - Her 10 saniyede güncellenir")
            time.sleep(0.1)  # Force refresh trigger
        
        # Manual refresh button
        if st.button("🔄 Manuel Yenileme", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        
        st.markdown("---")
        
        # System information
        st.subheader("📊 Sistem Bilgileri")
        
        # Check files
        pkl_exists = "✅" if os.path.exists(selected_session['pkl_file']) else "❌"
        dir_exists = "✅" if selected_session['image_dir'] and os.path.exists(selected_session['image_dir']) else "❌"
        
        st.write(f"PKL Dosyası: {pkl_exists}")
        st.write(f"Görüntü Dizini: {dir_exists}")
        
        if os.path.exists(selected_session['pkl_file']):
            pkl_mod_time = os.path.getmtime(selected_session['pkl_file'])
            st.write(f"Son PKL Güncellemesi:")
            st.write(f"{format_timestamp(pkl_mod_time)}")

    # Load selected session data
    pkl_data, pkl_error = load_pkl_data(selected_session['pkl_file'])
    image_data = load_images_by_id(selected_session['image_dir'])
    
    # Calculate stats
    stats = get_session_stats(pkl_data, image_data)

    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "🚗 Araç Galerisi", "📈 İstatistikler", "🗂️ Oturum Yöneticisi", "⚙️ Sistem Durumu"])

    with tab1:
        st.header(f"📊 Ana Dashboard - {selected_session['session_id']}")
        
        # Real-time metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Toplam Araç", stats['total_vehicles'])
        
        with col2:
            st.metric("Kayıtlı Görüntü", stats['total_images_disk'])
        
        with col3:
            st.metric("Aktif Araç", stats['active_vehicles'])
        
        with col4:
            st.metric("Mevcut Frame", stats['current_frame'])

        st.markdown("---")

        # Vehicle data table
        if pkl_data:
            st.subheader("🚗 Araç Listesi")
            
            df = create_vehicle_dataframe(pkl_data, image_data)
            
            if not df.empty:
                # Add search and filtering
                col1, col2 = st.columns(2)
                
                with col1:
                    search_id = st.text_input("🔍 Araç ID'sine göre filtrele:", "")
                
                with col2:
                    class_filter = st.selectbox(
                        "🚗 Sınıfa göre filtrele:",
                        ["Tümü"] + list(stats['class_distribution'].keys())
                    )
                
                # Apply filters
                df_filtered = df.copy()
                
                if search_id:
                    try:
                        search_id_int = int(search_id)
                        df_filtered = df_filtered[df_filtered['ID'] == search_id_int]
                    except ValueError:
                        pass
                
                if class_filter != "Tümü":
                    df_filtered = df_filtered[df_filtered['Sınıf'] == class_filter.upper()]
                
                # Sort by ID
                df_filtered = df_filtered.sort_values('ID')
                
                # Display table
                if not df_filtered.empty:
                    st.dataframe(
                        df_filtered,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("Filtreye uygun araç bulunamadı.")
            else:
                st.info("Henüz araç verisi bulunmuyor.")
        else:
            if pkl_error:
                st.error(f"⚠️ {pkl_error}")
            else:
                st.info("PKL verisi yükleniyor...")

    with tab2:
        st.header(f"🚗 Araç Galerisi - {selected_session['session_id']}")
        
        # Search and filter controls
        col1, col2, col3 = st.columns(3)
        with col1:
            search_vehicle_id = st.text_input("Araç ID'sine göre ara:", key="gallery_search")
        with col2:
            show_only_with_images = st.checkbox("Sadece görüntüsü olanları göster", value=True)
        with col3:
            max_images_per_vehicle = st.slider("Araç başına max görüntü:", 1, 10, 4)

        # Filter gallery
        if search_vehicle_id:
            try:
                search_id = int(search_vehicle_id)
                filtered_image_data = {search_id: image_data.get(search_id, [])}
            except ValueError:
                filtered_image_data = image_data
        else:
            filtered_image_data = image_data

        if show_only_with_images:
            filtered_image_data = {k: v for k, v in filtered_image_data.items() if v}

        if not filtered_image_data:
            st.info("Belirtilen kriterlere uygun araç bulunamadı.")
        else:
            # Display vehicles
            for vehicle_id in sorted(filtered_image_data.keys()):
                images = filtered_image_data[vehicle_id][:max_images_per_vehicle]
                color = get_vehicle_color(vehicle_id)
                
                # Vehicle info from PKL if available
                vehicle_info = ""
                if pkl_data and 'vehicle_gallery' in pkl_data and vehicle_id in pkl_data['vehicle_gallery']:
                    entry = pkl_data['vehicle_gallery'][vehicle_id]
                    vehicle_class = entry.get('class', 'unknown').upper()
                    last_seen = entry.get('last_seen', 0)
                    frame_info = f"Frame: {last_seen}" if last_seen > 0 else ""
                    vehicle_info = f"{vehicle_class} | {frame_info}"
                
                # Vehicle header with color
                st.markdown(f"""
                <div style="background-color: rgba({color[0]}, {color[1]}, {color[2]}, 0.2); 
                           padding: 10px; border-radius: 5px; margin: 10px 0;">
                    <h3>🚗 Araç ID: {vehicle_id:03d} ({len(filtered_image_data[vehicle_id])} görüntü) {vehicle_info}</h3>
                </div>
                """, unsafe_allow_html=True)
                
                if images:
                    # Display images in columns
                    cols = st.columns(min(4, len(images)))
                    for i, img_data in enumerate(images):
                        col = cols[i % len(cols)]
                        
                        try:
                            # Load and display image
                            img = Image.open(img_data['path'])
                            col.image(
                                img, 
                                caption=f"{img_data['filename']}\n{format_timestamp(img_data['timestamp'])}", 
                                use_column_width=True
                            )
                        except Exception as e:
                            col.error(f"Görüntü yüklenirken hata: {str(e)}")
                
                st.markdown("---")

    with tab3:
        st.header(f"📈 Sistem İstatistikleri - {selected_session['session_id']}")
        
        if pkl_data:
            # System settings
            settings = pkl_data.get('settings', {})
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("⚙️ Sistem Ayarları")
                st.write(f"**Benzerlik Eşiği:** {settings.get('similarity_threshold', 'N/A')}")
                st.write(f"**Pozisyon Toleransı:** {settings.get('position_tolerance', 'N/A')}")
                st.write(f"**Maks Eksik Frame:** {settings.get('max_missing_frames', 'N/A')}")
                st.write(f"**Araç Başına Maks Görüntü:** {settings.get('max_images_per_vehicle', 'N/A')}")
            
            with col2:
                st.subheader("📊 Performans Bilgileri")
                total_saved_images = pkl_data.get('total_saved_images', 0)
                timestamp = pkl_data.get('timestamp', 0)
                
                st.write(f"**Toplam Kaydedilen Görüntü:** {total_saved_images}")
                st.write(f"**Son Kaydetme:** {format_timestamp(timestamp) if timestamp else 'N/A'}")
                st.write(f"**Görüntü Dizini:** {pkl_data.get('image_directory', 'N/A')}")
            
            # Vehicle class distribution
            st.subheader("🚗 Araç Sınıfı Dağılımı")
            
            if stats['class_distribution']:
                # Create chart data
                chart_data = pd.DataFrame.from_dict(
                    stats['class_distribution'], 
                    orient='index', 
                    columns=['Sayı']
                )
                st.bar_chart(chart_data)
                
                # Detailed breakdown
                st.subheader("📋 Detaylı Dökümantasyon")
                for class_name, count in stats['class_distribution'].items():
                    st.write(f"**{class_name.upper()}:** {count} araç")
            else:
                st.info("Henüz araç sınıfı verisi bulunmuyor.")
                
            # Additional stats
            st.subheader("📊 Oturum Özeti")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("PKL Görüntü Sayısı", stats['total_images_pkl'])
            
            with col2:
                st.metric("Disk Görüntü Sayısı", stats['total_images_disk'])
            
            with col3:
                sync_status = "✅ Senkron" if stats['total_images_pkl'] == stats['total_images_disk'] else "⚠️ Asenkron"
                st.metric("Senkronizasyon", sync_status)
                
        else:
            st.error("İstatistik verileri yüklenemedi.")

    with tab4:
        st.header("🗂️ Oturum Yöneticisi")
        
        st.subheader("📋 Tüm Oturumlar")
        
        # Sessions overview
        sessions_data = []
        for session in sessions:
            # Load session data to get basic stats
            session_pkl_data, _ = load_pkl_data(session['pkl_file'])
            session_image_data = load_images_by_id(session['image_dir'])
            session_stats = get_session_stats(session_pkl_data, session_image_data)
            
            sessions_data.append({
                'Oturum ID': session['session_id'],
                'Ana Klasör': session['main_dir'],
                'Tarih': session['formatted_time'],
                'Toplam Araç': session_stats['total_vehicles'],
                'Görüntü Sayısı': session_stats['total_images_disk'],
                'Aktif Araç': session_stats['active_vehicles'],
                'Son Frame': session_stats['current_frame']
            })
        
        if sessions_data:
            sessions_df = pd.DataFrame(sessions_data)
            st.dataframe(sessions_df, use_container_width=True, hide_index=True)
        else:
            st.info("Oturum verisi bulunamadı.")
        
        # Session cleanup options
        st.subheader("🧹 Oturum Temizliği")
        st.warning("⚠️ Bu işlemler geri alınamaz! Dikkatli olun.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Boş Oturumları Temizle", use_container_width=True):
                # Bu özellik güvenlik nedeniyle devre dışı bırakılabilir
                st.info("Bu özellik güvenlik nedeniyle devre dışı bırakılmıştır.")
        
        with col2:
            if st.button("📊 Tüm Oturumları Yeniden Tara", use_container_width=True):
                st.cache_data.clear()
                st.rerun()

    with tab5:
        st.header("⚙️ Sistem Durumu ve Optimizasyonlar")
        
        # Current session status
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📁 Aktif Oturum Durumu")
            
            # PKL file status
            if os.path.exists(selected_session['pkl_file']):
                pkl_size = os.path.getsize(selected_session['pkl_file'])
                st.success(f"✅ PKL Dosyası: {pkl_size/1024:.1f} KB")
                st.write(f"📄 {os.path.basename(selected_session['pkl_file'])}")
            else:
                st.error("❌ PKL dosyası bulunamadı")
            
            # Image directory status
            if selected_session['image_dir'] and os.path.exists(selected_session['image_dir']):
                image_count = len([f for f in os.listdir(selected_session['image_dir']) 
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                st.success(f"✅ Görüntü Dizini: {image_count} dosya")
                st.write(f"📁 {os.path.basename(selected_session['image_dir'])}")
            else:
                st.error("❌ Görüntü dizini bulunamadı")
        
        with col2:
            st.subheader("🚀 Optimizasyonlar")
            optimizations = [
                "✅ 256 boyutlu hızlı özellik vektörü",
                "✅ Her 5 karede bir Re-ID",
                "✅ Asenkron görüntü kaydetme",
                "✅ Araç başına maksimum 2 görüntü",
                "✅ Optimize edilmiş ışık tespiti",
                "✅ Daha kısa hafıza süresi (150 frame)",
                "✅ Thread-safe işlemler",
                "✅ PKL + klasör dual kayıt",
                "✅ Otomatik oturum yönetimi"
            ]
            
            for opt in optimizations:
                st.write(opt)
        
        # System overview
        st.subheader("🎯 Sistem Özeti")
        
        # Overall statistics
        total_sessions = len(sessions)
        total_vehicles_all = sum(get_session_stats(load_pkl_data(s['pkl_file'])[0], 
                                                  load_images_by_id(s['image_dir']))['total_vehicles'] 
                                for s in sessions)
        total_images_all = sum(get_session_stats(load_pkl_data(s['pkl_file'])[0], 
                                                load_images_by_id(s['image_dir']))['total_images_disk'] 
                              for s in sessions)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Toplam Oturum", total_sessions)
        
        with col2:
            st.metric("Toplam Araç (Tüm Oturumlar)", total_vehicles_all)
        
        with col3:
            st.metric("Toplam Görüntü (Tüm Oturumlar)", total_images_all)
        
        # Performance targets
        st.subheader("🎯 Performans Hedefleri")
        st.info("**Hedef FPS:** 4-5+ | **Hedef Gecikme:** <200ms | **Hedef Doğruluk:** >85%")
        
        # Current session details
        st.subheader("📝 Aktif Oturum Detayları")
        if pkl_data:
            st.json({
                "session_id": selected_session['session_id'],
                "main_directory": selected_session['main_dir'],
                "next_vehicle_id": pkl_data.get('next_vehicle_id', 'N/A'),
                "last_update": format_timestamp(pkl_data.get('timestamp', 0)),
                "total_vehicles": len(pkl_data.get('vehicle_gallery', {})),
                "current_frame": pkl_data.get('frame_count', 0),
                "settings": pkl_data.get('settings', {})
            })
        else:
            st.error("Aktif oturum verileri yüklenemedi.")

    # Auto-refresh mechanism
    if auto_refresh:
        time.sleep(10)
        st.rerun()

# Run the application
if __name__ == "__main__":
    main()