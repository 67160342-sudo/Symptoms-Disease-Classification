import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import os

# ===== 1. ตั้งค่าหน้าเว็บ =====
st.set_page_config(page_title="ระบบวิเคราะห์โรคจากอาการ", page_icon="🏥", layout="centered")


# ===== 2. โหลดโมเดลและข้อมูล =====
@st.cache_resource
def load_assets():
    # กำหนดเส้นทางไฟล์
    model_path = "model_artifacts/diabetes_pipeline.pkl"
    if not os.path.exists(model_path):
        model_path = "model_artifacts/healthcare_model.pkl"

    metadata_path = "model_artifacts/model_metadata.json"

    # เช็คว่ามีไฟล์อยู่จริงหรือไม่
    if not os.path.exists(model_path) or not os.path.exists(metadata_path):
        st.error(f"❌ ไม่พบไฟล์โมเดลหรือ Metadata ในโฟลเดอร์ model_artifacts กรุณาตรวจสอบว่ามีไฟล์อยู่จริง")
        st.stop()

    # โหลดไฟล์เข้าสู่ระบบ
    model = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


with st.spinner("กำลังเตรียมระบบวิเคราะห์..."):
    model, metadata = load_assets()

    # ดึงรายชื่ออาการออกมาจาก feature_names (ตัด 3 คอลัมน์แรกคือ Age, Gender, Symptom_Count ออก)
    feature_names = metadata.get("feature_names", [])
    if len(feature_names) > 3:
        symptoms_list = feature_names[3:]
    else:
        symptoms_list = []

# ===== 3. แถบด้านข้าง (Sidebar) =====
with st.sidebar:
    st.header("📊 ข้อมูลโมเดล AI")
    st.write(f"**โมเดลที่ใช้:** {metadata.get('model_type', 'Random Forest')}")
    st.write(f"**ความแม่นยำ:** {metadata.get('accuracy', 0) * 100:.2f}%")

    # แสดงจำนวนข้อมูลที่ใช้เทรน (ถ้ามี)
    if 'training_samples' in metadata:
        st.write(f"**จำนวนข้อมูลเทรน:** {metadata['training_samples']:,} ราย")

    st.divider()
    st.caption("พัฒนาโดย: กลุ่มวิจัย ML Healthcare")

# ===== 4. หน้าจอหลัก (UI) =====
st.title("🏥 ระบบพยากรณ์โรคจากอาการเบื้องต้น")
st.markdown("กรุณาระบุข้อมูลส่วนตัวและเลือกอาการที่คุณพบ ระบบจะวิเคราะห์หาโรคที่สอดคล้องที่สุดตามหลักสถิติ")
st.divider()

st.subheader("📋 ข้อมูลและอาการ")
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("อายุ (ปี)", min_value=0, max_value=120, value=25)
with col2:
    gender = st.selectbox("เพศ", ["Male", "Female", "Other"])

# อาการแสดงเป็น Dropdown แบบเลือกได้หลายอัน
user_symptoms = st.multiselect(
    "เลือกอาการที่คุณพบ (สามารถเลือกได้หลายอาการ)",
    options=symptoms_list,
    help="พิมพ์เพื่อค้นหาอาการได้เลยครับ"
)

st.divider()

# ===== 5. ปุ่มวิเคราะห์และประมวลผล =====
if st.button("🔍 เริ่มการวิเคราะห์", type="primary", use_container_width=True):
    if not user_symptoms:
        st.warning("⚠️ โปรดเลือกอาการอย่างน้อย 1 รายการก่อนวิเคราะห์")
    else:
        with st.spinner("กำลังประมวลผลข้อมูล..."):
            try:
                # 1. สร้างตารางจำลองที่มีคอลัมน์เหมือนตอนเทรนเป๊ะๆ
                input_df = pd.DataFrame(0, index=[0], columns=feature_names)

                # 2. ใส่ค่าพื้นฐาน
                gender_map = {'Male': 0, 'Female': 1, 'Other': 2}

                if 'Age' in input_df.columns:
                    input_df.at[0, 'Age'] = age

                # เช็คว่าตอนเทรนใช้ชื่อ Gender หรือ Gender_Encoded
                if 'Gender' in input_df.columns:
                    input_df.at[0, 'Gender'] = gender_map[gender]
                elif 'Gender_Encoded' in input_df.columns:
                    input_df.at[0, 'Gender_Encoded'] = gender_map[gender]

                if 'Symptom_Count' in input_df.columns:
                    input_df.at[0, 'Symptom_Count'] = len(user_symptoms)

                # 3. ใส่ 1 ให้กับอาการที่ผู้ใช้เลือก
                for s in user_symptoms:
                    if s in input_df.columns:
                        input_df.at[0, s] = 1

                # 4. พยากรณ์ผลลัพธ์
                prediction = model.predict(input_df)[0]

                # หาเปอร์เซ็นต์ความมั่นใจ
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(input_df)[0]
                    max_prob = np.max(probs)
                else:
                    max_prob = 0.95

                # 5. แสดงผลบนหน้าเว็บ
                st.success(f"### 🩺 โรคที่คาดว่าเป็น: **{prediction}**")
                st.write(f"**ความเชื่อมั่นของโมเดล:** {max_prob * 100:.2f}%")
                st.progress(float(max_prob))

                st.info(
                    "💡 **ข้อควรระวัง:** ผลลัพธ์นี้เกิดจากการวิเคราะห์ทางสถิติของ AI ไม่ใช่การวินิจฉัยทางการแพทย์ โปรดพบแพทย์หากอาการรุนแรง")

            except Exception as e:
                st.error(f"เกิดข้อผิดพลาดในการพยากรณ์: จำนวนหรือชื่อคอลัมน์อาจไม่ตรงกับโมเดล ({e})")