from dotenv import load_dotenv
import os

# load .env from current working directory
load_dotenv()

print("CURRENT DIR:", __import__("os").getcwd())
print("Files here:", sorted([f for f in __import__("os").listdir(".") if not f.startswith(".")]))
print("TELEGRAM_TOKEN:", os.getenv("TELEGRAM_TOKEN"))