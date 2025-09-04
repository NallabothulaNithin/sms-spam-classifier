import streamlit as st
import joblib

# Load trained model + vectorizer
model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# ---------------- UI ----------------
st.set_page_config(page_title="SMS Spam Classifier", page_icon="📱", layout="centered")

st.title("📱 SMS Spam Classifier")
st.write("Easily check if an SMS is **Spam** or **Ham (legit)**.")

# Input box
user_input = st.text_area("✉️ Enter your SMS message:", height=150)

# Predict button
if st.button("🔮 Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please type a message first.")
    else:
        # Transform input
        transformed = vectorizer.transform([user_input])
        prediction = model.predict(transformed)[0]
        proba = model.predict_proba(transformed)[0]

        # Show result
        if prediction == 1:
            st.error(f"🚨 This message is **SPAM**! (Confidence: {proba[1]*100:.2f}%)")
        else:
            st.success(f"✅ This message is **HAM (Legit)**! (Confidence: {proba[0]*100:.2f}%)")

# Footer
st.markdown("---")
st.caption("Made with ❤️ using Streamlit")
