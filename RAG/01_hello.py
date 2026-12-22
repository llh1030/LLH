"""
第 2 步：验证 DeepSeek API 能通。
跑通这个再去写 RAG，不然出问题分不清是网络还是代码。

运行前先设置环境变量（Windows PowerShell）：
    $env:DEEPSEEK_API_KEY="sk-你的key"
运行：
    python 01_hello.py
"""
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

resp = client.chat.completions.create(
    model="deepseek-flash",
    messages=[{"role": "user", "content": "用一句话说明什么是检索增强生成。"}],
    # 关键：关闭思考模式。默认是开的，会多烧 2-5 倍的输出 token。
    extra_body={"thinking": {"type": "disabled"}},
)

print(resp.choices[0].message.content)
print("\n本次用量：", resp.usage)
