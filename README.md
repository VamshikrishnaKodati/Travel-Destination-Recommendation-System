
# 🌍 Travel Destination Recommendation System  

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)  
[![NLP](https://img.shields.io/badge/NLP-Natural%20Language%20Processing-green)](#)  
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn)](#)  
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen)](#)  

---

## 📌 Overview  
The **Travel Destination Recommendation System** is an AI-powered project that suggests **personalized travel destinations** based on a user’s **preferences and natural language queries**.  
It uses **NLP + Machine Learning techniques** to analyze text and recommend destinations that best match the input.  

---

## 🎯 Problem Statement  
Travelers often face difficulty choosing the right destinations that align with their **interests, mood, and budget**.  
This system solves that problem by providing **smart recommendations** using **TF-IDF + Cosine Similarity**.  

---

## ⚙️ Tech Stack  
- 🐍 Python  
- 🧠 NLP (NLTK / spaCy)  
- 📊 Scikit-learn (TF-IDF, Cosine Similarity)  
- 🗂️ Pandas, NumPy  
- 🌐 Flask *(optional for web deployment)*  

---

## 🔑 Features  
✨ Accepts natural language queries (*“I want a peaceful beach vacation with water sports”*)  
✨ Uses **TF-IDF** vectorization for text representation  
✨ Calculates **cosine similarity** to find best matches  
✨ Recommends **top N destinations** with descriptions  
✨ Extendable for web app & APIs  

---

## 🖥️ Workflow  

```mermaid
graph TD;
    A[User Input] --> B[Text Preprocessing];
    B --> C[TF-IDF Vectorization];
    C --> D[Cosine Similarity];
    D --> E[Top Travel Recommendations];
````

---

## 📊 Example

**User Input:**
`I want a historical place with cultural significance and architecture.`

**Top Recommendations:**

1. 🏛️ Rome, Italy 🇮🇹
2. 🏺 Athens, Greece 🇬🇷
3. 🏰 Jaipur, India 🇮🇳

---

## 📂 Project Structure

```
📦 travel-recommendation-system
 ┣ 📜 app.py             # Flask app (if deployed)
 ┣ 📜 recommender.py     # Core recommendation logic
 ┣ 📜 dataset.csv        # Travel destinations data
 ┣ 📜 requirements.txt   # Dependencies
 ┗ 📜 README.md          # Project Documentation
```

---

## 🚀 Getting Started

### 🔧 Installation

```bash
# Clone the repository
git clone https://github.com/VamshikrishnaKodati/Travel-Destination-Recommendation-System.git
cd Travel-Destination-Recommendation-System

# Install dependencies
pip install -r requirements.txt
```

### ▶️ Run the Project

```bash
python recommender.py
```

For Flask Web App:

```bash
python app.py
```

---

## 🚀 Future Enhancements

* 🔗 Integrate **Google Maps API** for live data
* 💸 Add **budget & climate filters**
* 🎨 Deploy with a **React + Flask frontend**
* 🌍 Expand dataset for global destinations

---

## 👨‍💻 My Contribution

✔️ Built complete **NLP pipeline** (preprocessing, TF-IDF, similarity)
✔️ Designed & implemented **recommendation engine**
✔️ Handled **dataset cleaning & feature engineering**
✔️ Proposed **future improvements** for scalability

---

## 🌟 Acknowledgements

This project was created as part of my **AI/ML learning journey**.
Special thanks to open-source libraries like **NLTK, Scikit-learn, and Flask** for making this possible.

---

```





