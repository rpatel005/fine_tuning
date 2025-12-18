from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login
import torch
from peft import PeftModel
import os

hf_api_key = os.getenv("hf_api_key")
login(hf_api_key)

model_id = "google/gemma-2-2b-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)#.to("cuda")
model = AutoModelForCausalLM.from_pretrained(
    model=model_id,
    device_map = "auto"
).to("cuda")

messages = [
    {"role": "user", "content":"What is bluetooth technology?"}
]
text = tokenizer.apply_chat_template(messages, return_tensors="pt", return_dict=True).to("cuda")

def gemma_peft_reponse():
    ft_model = PeftModel.from_pretrained(
        model,
        "\gemma_ft\checkpoint-300", # finetuned gemma response
        torch_dtype =torch.float16,
        is_trainable=False
    )
    outputs = ft_model.generate(
        **text,
        max_new_token=1024,
        output_scores=True,
        return_dict_in_generate=True
        )
    response = tokenizer.decode(outputs.sequence[0])
    print("Peft Gemma response: ", response)

    return response

def gemma_peft_reponse():
    outputs = model.generate(
        **text,
        max_new_token=1024,
        output_scores=True,
        return_dict_in_generate=True
        )
    response = tokenizer.decode(outputs.sequence[0])
    print("Gemma response: ", response)

    return response

