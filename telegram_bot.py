import os
import asyncio
import joblib
import csv
from datetime import datetime
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes

# ==========================
# Load environment variables
# ==========================
load_dotenv()  # loads .env from project root

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
if not TELEGRAM_TOKEN:
    raise RuntimeError("TELEGRAM_TOKEN not set. Add it to a .env file.")

SPAM_THRESHOLD = float(os.getenv("SPAM_THRESHOLD", 0.55))
SEMAPHORE = asyncio.Semaphore(4)

# ==========================
# Load ML model, vectorizer, selector
# ==========================
try:
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    selector = joblib.load("selector.pkl")
except FileNotFoundError:
    raise RuntimeError("Model files not found. Make sure spam_model.pkl, vectorizer.pkl, selector.pkl exist.")

# ==========================
# Logging setup: quarterly CSV
# ==========================
today = datetime.now()
quarter = (today.month - 1) // 4 + 1  # 4-month period: 1–3 → Q1, 4–6 → Q2, etc.
LOG_FILE = f"classified_messages_{today.year}_Q{quarter}.csv"

# Initialize CSV if not exists
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "user", "message", "prob_spam", "label"])

# ==========================
# Telegram message handler
# ==========================
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (update.message.text or "").strip()
    user = update.message.from_user.username or update.message.from_user.first_name

    if not text:
        await update.message.reply_text("Please send text.")
        return

    # Simple greeting responses
    if text.lower() in {"hi", "hello", "hey"}:
        await update.message.reply_text("Hi there! That was fast.")
        return

    await update.message.reply_text("Checking if this is spam...")

    try:
        # Vectorize and select features
        X = await asyncio.to_thread(vectorizer.transform, [text])
        X_new = await asyncio.to_thread(selector.transform, X)

        # Predict spam probability
        async with SEMAPHORE:
            prediction = await asyncio.to_thread(model.predict_proba, X_new)
        prob_spam = float(prediction[0, 1])
        label = "spam" if prob_spam >= SPAM_THRESHOLD else "ham"

        # Reply to user
        await update.message.reply_text(
            f"{'⚠️ Spam' if label=='spam' else 'Not spam'} (prob={prob_spam:.2f})"
        )

        # Append message to quarterly CSV
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now(), user, text, prob_spam, label])

        # Console logging for debugging
        print(f"[{datetime.now()}] {user}: {text} → {label} (prob={prob_spam:.2f})")

    except Exception as e:
        await update.message.reply_text("Sorry, I couldn't process that message.")
        print("Error processing message:", e)

# ==========================
# Main bot runner
# ==========================
def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print("Bot is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
