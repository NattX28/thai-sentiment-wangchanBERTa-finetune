# 🇹🇭 Thai Sentiment Analysis

[![BERT Model](https://img.shields.io/badge/BERT-WangchanBERTa-fcc624?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/NattX28/thai-sentiment-wangchanberta-finetune-model)
[![Live Demo](https://img.shields.io/badge/🤗-Live_Demo-yellow?style=for-the-badge)](https://huggingface.co/spaces/NattX28/thai-sentiment-wangchanberta-finetune-model-demo)


> Fine-tuned WangchanBERTa for Thai sentiment classification. **79.56% accuracy** on 40K restaurant reviews.

**[🚀 Live Demo](https://huggingface.co/spaces/NattX28/thai-sentiment-wangchanberta-finetune-model-demo)** • **[📦 Model](https://huggingface.co/NattX28/thai-sentiment-wangchanberta-finetune-model)**

![Demo](images/demo.png)

## What it does

Classifies Thai text as positive or negative sentiment using a fine-tuned BERT model.

**Tech:** PyTorch • Transformers • WangchanBERTa • Gradio • HuggingFace

## Quick Start

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis", 
                     model="NattX28/thai-sentiment-wangchanberta-finetune-model")

classifier("อาหารอร่อยมาก บริการดีเยี่ยม")
# → [{'label': 'POSITIVE', 'score': 0.83}]
```

## Training Details

- **Dataset:**
    - Source: [Wongnai restaurant reviews](https://huggingface.co/datasets/Wongnai/wongnai_reviews)
    - Total samples: 46,203
    - Split:
        - Training: 40,000 reviews
        - Testing: 6,203 reviews
    - Labels: Star ratings (1–5)



    - Features:
        - review_body: Thai text review
        - star_rating: Rating score (0–4)

    ### Class Distribution (Training Set)

    | Star Rating | Count | Percentage |
    |------------|-------|------------|
    | 0 | 415 | 1.0% |
    | 1 | 1,845 | 4.6% |
    | 2 | 12,171 | 30.4% |
    | 3 | 18,770 | 46.9% |
    | 4 | 6,799 | 17.0% |

- **Base Model:** WangchanBERTa (Thai BERT)
- **Accuracy:** 79.56%(3 epoch due to GPU limits)
- **Challenges:**
    - Class imbalance in rating distribution, particularly in multi-class setting
    where some classes account for less than 2% of the data
    - Moderate imbalance in binary sentiment classification
    (Positive: 63.9%, Negative: 36.1%)
    - Applied class-weighted loss to reduce bias toward majority classes

---

**Built by:** [Your Name](https://github.com/NattX28) • CS Year 3 Student
