# 🧠 NL2SQL using Retrieval-Augmented Generation (RAG)

This project is a **Retrieval-Augmented Generation (RAG)** based Natural Language to SQL (NL2SQL) system that converts user questions into SQL queries. It retrieves the most relevant database schema using **FAISS** and **Sentence Transformers**, then uses a **LoRA fine-tuned BART Large** model to generate accurate SQL queries.

## 🚀 Features

- Natural Language to SQL conversion
- RAG-based schema retrieval
- FAISS vector search
- LoRA fine-tuned BART Large model
- Sentence Transformer embeddings
- Supports multiple Spider dataset databases

## 🛠️ Tech Stack

- Python 3.12
- PyTorch
- Hugging Face Transformers
- PEFT (LoRA)
- FAISS
- Sentence Transformers
- SQLite
- Spider Dataset

## 📂 Project Structure

```
nl2sql_demo/
├── bart_large_lora_spider/
├── spider/
├── main.py
├── nl2sqlSchemas.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation

```bash
git clone <repository-url>
cd nl2sql_demo

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

## ▶️ Run

```bash
python main.py

```
http://localhost:8501

## 🔄 Workflow

1. User enters a natural language question.
2. Sentence Transformer creates embeddings.
3. FAISS retrieves the relevant database schema.
4. Retrieved schema is combined with the question.
5. LoRA fine-tuned BART generates the SQL query.

## 📌 Example

**Input**

```
Show all students older than 20.
```

**Output**

```sql
SELECT name
FROM Student
WHERE age > 20;
```

## 👨‍💻 Author

**Ashish Reddy Pakala**
