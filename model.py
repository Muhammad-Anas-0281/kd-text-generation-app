from transformers import AutoTokenizer, AutoModelForCausalLM

def load_models():
    # ✅ KD MODEL (your trained model)
    kd_path = "model"
    kd_tokenizer = AutoTokenizer.from_pretrained(kd_path)
    kd_model = AutoModelForCausalLM.from_pretrained(kd_path)

    # ✅ GPT-2 SMALL (baseline model)
    gpt2_name = "gpt2"
    gpt2_tokenizer = AutoTokenizer.from_pretrained(gpt2_name)
    gpt2_model = AutoModelForCausalLM.from_pretrained(gpt2_name)

    return (kd_tokenizer, kd_model), (gpt2_tokenizer, gpt2_model)


def generate_text(tokenizer, model, prompt, max_length, temperature, top_k):
    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_length=max_length,
        temperature=temperature,
        do_sample=True,
        top_k=top_k,
        top_p=0.9,
        repetition_penalty=1.3,
        no_repeat_ngram_size=3
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)