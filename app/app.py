import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "NattX28/thai-sentiment-wangchanberta-finetune-model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()


def predict(text):
    if not text.strip():
        return "กรุณาใส่ข้อความ", ""

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=416)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]
        pred = torch.argmax(outputs.logits, dim=1).item()

    label = "😊 Positive" if pred == 1 else "😔 Negative"
    conf = f"{probs[pred] * 100:.1f}%"
    details = f"Positive: {probs[1] * 100:.1f}% | Negative: {probs[0] * 100:.1f}%"

    return label, conf, details


examples = [["อาหารอร่อยมาก บริการดีเยี่ยม"], ["ของเน่า รสชาติแย่มาก"], ["ราคาแพงไป คุณภาพไม่คุ้ม"]]

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🇹🇭 Thai Sentiment Analysis")

    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="ข้อความ", lines=3)
            btn = gr.Button("วิเคราะห์", variant="primary")
        with gr.Column():
            label_out = gr.Textbox(label="ผลลัพธ์")
            conf_out = gr.Textbox(label="ความมั่นใจ")
            detail_out = gr.Textbox(label="รายละเอียด")

    gr.Examples(examples, text, [label_out, conf_out, detail_out], predict)
    btn.click(predict, text, [label_out, conf_out, detail_out])

demo.launch()
