import torch
import torch.nn as nn
from torch.nn import functional as F
import math

# 超参数设置
batch_size = 32  # 批量大小
block_size = 8   # 最大上下文长度（要包含至少2个历史词）
max_iters = 5000  # 增加迭代次数，因为Trigram更复杂
eval_interval = 500
learning_rate = 1e-2
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 64  # 增加嵌入维度，因为Trigram需要更多表达能力
# ------------

torch.manual_seed(1337)

# 读取数据
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# 将文本数据转换为张量
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    """获取批次数据 - 特别注意：Trigram需要至少3个字符的序列"""
    data = train_data if split == 'train' else val_data
    # 确保起始索引不会超出范围（需要block_size+1个字符）
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class TrigramLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embd=64):
        super().__init__()
        self.vocab_size = vocab_size
        
        # 1. 字符嵌入层：将每个字符映射为向量
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        
        # 2. 位置嵌入层：我们需要处理前两个字符的位置信息
        # 对于Trigram，我们关心前两个字符的相对位置
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        
        # 3. 线性层用于组合前两个字符的信息
        # 输入：前两个字符的嵌入（每个n_embd维），输出：组合后的特征
        self.combine_layer = nn.Linear(2 * n_embd, n_embd)
        
        # 4. 隐藏层增加模型表达能力
        self.hidden = nn.Linear(n_embd, n_embd)
        
        # 5. 输出层：预测下一个字符的logits
        self.lm_head = nn.Linear(n_embd, vocab_size)
        
        # 6. Dropout防止过拟合
        self.dropout = nn.Dropout(0.1)
        
        # 7. 激活函数
        self.relu = nn.ReLU()
        
    def forward(self, idx, targets=None):
        B, T = idx.shape  # B=批量大小, T=序列长度
        
        # 确保序列长度至少为2（Trigram需要前两个字符）
        if T < 2:
            # 如果序列太短，需要padding
            padding = torch.zeros((B, 2-T), dtype=torch.long, device=idx.device)
            idx = torch.cat([padding, idx], dim=1)
            T = 2
        
        # 获取字符嵌入 (B, T, n_embd)
        tok_emb = self.token_embedding_table(idx)
        
        # 获取位置嵌入 (T, n_embd)
        pos = torch.arange(T, device=device)
        pos_emb = self.position_embedding_table(pos)  # (T, n_embd)
        
        # 添加位置嵌入到字符嵌入中
        x = tok_emb + pos_emb  # (B, T, n_embd)
        
        # 对于Trigram，我们需要考虑前两个字符的组合
        logits_list = []
        
        # 遍历每个位置，使用前两个字符预测下一个字符
        for t in range(T):
            if t >= 1:  # 需要至少一个前驱字符
                # 获取前一个字符的嵌入
                prev_emb = x[:, t-1, :]  # (B, n_embd)
                
                if t >= 2:  # Trigram：使用前两个字符
                    prev2_emb = x[:, t-2, :]  # (B, n_embd)
                    # 组合前两个字符的信息
                    combined = torch.cat([prev2_emb, prev_emb], dim=-1)  # (B, 2*n_embd)
                else:  # Bigram回退：只有一个前驱字符时
                    combined = torch.cat([prev_emb, torch.zeros_like(prev_emb)], dim=-1)
                
                # 通过神经网络处理组合特征
                h = self.combine_layer(combined)  # (B, n_embd)
                h = self.relu(h)
                h = self.dropout(h)
                h = self.hidden(h)  # (B, n_embd)
                h = self.relu(h)
                
                # 预测下一个字符的logits
                logits_t = self.lm_head(h)  # (B, vocab_size)
            else:
                # 对于序列开头，使用零logits
                logits_t = torch.zeros((B, self.vocab_size), device=device)
            
            logits_list.append(logits_t)
        
        # 将logits堆叠成 (B, T, vocab_size)
        logits = torch.stack(logits_list, dim=1)
        
        # 计算损失（如果有targets）
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        """生成文本 - 特别处理Trigram的上下文"""
        for _ in range(max_new_tokens):
            # 确保idx至少有2个字符（Trigram需要）
            if idx.shape[1] < 2:
                # 如果太短，使用最后可用的字符
                context = idx[:, -idx.shape[1]:] if idx.shape[1] > 0 else idx
            else:
                # 取最后2个字符作为Trigram的上下文
                context = idx[:, -2:]
            
            # 获取预测结果
            logits, loss = self(context)
            # 取最后一个时间步的预测
            logits = logits[:, -1, :]
            
            # 转换为概率
            probs = F.softmax(logits, dim=-1)
            
            # 采样下一个字符
            idx_next = torch.multinomial(probs, num_samples=1)
            
            # 追加到序列
            idx = torch.cat((idx, idx_next), dim=1)
            
            # 可选：限制上下文长度以避免内存问题
            if idx.shape[1] > block_size * 2:
                idx = idx[:, -block_size:]
        
        return idx

# 创建模型实例
model = TrigramLanguageModel(vocab_size, n_embd=n_embd)
m = model.to(device)

print(f"模型参数数量: {sum(p.numel() for p in model.parameters())}")

# 优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# 训练循环
for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# 生成文本示例
print("\n" + "="*50)
print("生成的文本:")
print("="*50)

# 使用不同的起始字符生成文本
start_chars = ["I ", "Th", "Lo", "Ha"]
for start in start_chars:
    context = torch.tensor([encode(start)], dtype=torch.long, device=device)
    generated = decode(m.generate(context, max_new_tokens=100)[0].tolist())
    print(f"\n以 '{start}' 开头:\n{generated}\n")

# 保存模型
torch.save(model.state_dict(), 'trigram_model.pth')
print("模型已保存为 'trigram_model.pth'")