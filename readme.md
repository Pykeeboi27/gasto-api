Here is a **GitHub-ready `README.md`** written in proper Markdown. You can copy-paste this directly into your repository.

---

# Gasto AI – Expense Classification API

Gasto AI is a FastAPI-based machine learning service that automatically classifies short expense descriptions into predefined categories using a Hugging Face zero-shot transformer model. It is designed to support a student-focused mobile expense tracking application with Taglish-friendly input handling, fallback rules, and confidence scoring.

---

## 🚀 Features

- Zero-shot text classification (no training dataset required)
- Powered by Hugging Face Transformers
- Taglish and informal text preprocessing
- Rule-based fallback system for common expense terms
- Confidence score for every prediction
- RESTful API built with FastAPI
- Mobile-ready (React Native / Expo compatible)

---

## 🧠 Categories

Default supported categories:

- Food  
- Transport  
- Utilities  
- School  
- Entertainment  
- Shopping  
- Health  
- Others  

---

## 🛠️ Tech Stack

- Python 3.10+
- FastAPI
- Hugging Face Transformers
- PyTorch
- Uvicorn

---

## 📦 Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/gastos-api.git
cd gastos-api
````

2. (Optional) Create a virtual environment

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the server:

```bash
uvicorn main:app --reload
```

---

## 🔍 API Usage

### Endpoint

`POST /predict`

### Request Body

```json
{
  "text": "Jollibee chicken meal"
}
```

### Response

```json
{
  "category": "Food",
  "confidence": 0.92,
  "method": "zero-shot"
}
```

---

## 🧪 Testing (Terminal Mode)

Run:

```bash
python test.py
```

Example:

```bash
Enter expense: pamasahe papuntang school
{'category': 'Transport', 'confidence': 0.99, 'method': 'rule'}
```

---

## 📱 Mobile Integration

This API is designed to work with a React Native (Expo) frontend. The app sends expense descriptions to the `/predict` endpoint and receives the predicted category and confidence score.

---

## 🎯 Use Case

This project is built for a student-centered expense tracking application. It aims to reduce manual categorization, speed up expense logging, and support informal or Taglish inputs commonly used by students.

---

## ⚠️ Limitations

* Zero-shot models may misclassify very short or vague inputs
* Internet connection required
* Not optimized for offline use
* No on-device inference (yet)

---

## 🔮 Future Improvements

* Fine-tuning on real user-labeled data
* Smaller and faster model deployment
* Filipino-language-specific models
* Offline support
* Personalized user categories

---

## 📄 License

This project is for educational purposes.

---

## 👨‍💻 Author

Developed as part of an academic mobile application project.



