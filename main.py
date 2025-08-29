from transformers import pipeline
import torch

def main():
    print("Hello from gpt-oss-playground!")


if __name__ == "__main__":
    main()

model_id = "openai/gpt-oss-20b"

pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype="auto",
    device_map="auto",
)

messages = [
    {"role": "user", "content": "Write a funny German tweet about Volleyball."},
]

outputs = pipe(
    messages,
    max_new_tokens=256,
)

print(outputs[0]["generated_text"][-1])
