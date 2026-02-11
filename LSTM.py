import torch
import torch.nn as nn
from torch.nn import functional as F
import math

# 超参数设置
batch_size = 32
block_size = 8
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3  # LSTM需要更小的学习率
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 128  # 嵌入维度
n_hidden = 256  # LSTM隐藏层维度
n_layers = 2  # LSTM层数
dropout = 0.2  # Dropout率
# ------------

torch.manual_seed(1337)

# 读取数据
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    """获取批次数据"""
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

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

class TrigramLSTMModel(nn.Module):
    def __init__(self, vocab_size, n_embd=128, n_hidden=256, n_layers=2, dropout=0.2):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        
        # 1. 字符嵌入层
        self.embedding = nn.Embedding(vocab_size, n_embd)
        
        # 2. LSTM层 - 处理序列依赖关系
        self.lstm = nn.LSTM(
            input_size=n_embd,
            hidden_size=n_hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=False
        )
        
        # 3. Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 4. 输出层
        self.fc = nn.Linear(n_hidden, vocab_size)
        
        # 5. 初始化LSTM的隐藏状态
        self.init_weights()
    
    def init_weights(self):
        """初始化权重"""
        initrange = 0.1
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.fc.bias.data.zero_()
        self.fc.weight.data.uniform_(-initrange, initrange)
    
    def init_hidden(self, batch_size):
        """初始化LSTM隐藏状态"""
        return (torch.zeros(self.n_layers, batch_size, self.n_hidden).to(device),
                torch.zeros(self.n_layers, batch_size, self.n_hidden).to(device))
    
    def forward(self, x, targets=None, hidden=None):
        batch_size, seq_len = x.shape
        
        # 初始化隐藏状态
        if hidden is None:
            hidden = self.init_hidden(batch_size)
        
        # 嵌入层
        embeds = self.embedding(x)  # (batch_size, seq_len, n_embd)
        
        # LSTM前向传播
        lstm_out, hidden = self.lstm(embeds, hidden)  # lstm_out: (batch_size, seq_len, n_hidden)
        
        # Dropout
        lstm_out = self.dropout(lstm_out)
        
        # 全连接层
        logits = self.fc(lstm_out)  # (batch_size, seq_len, vocab_size)
        
        # 计算损失
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)
        
        return logits, loss, hidden
    
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """生成文本"""
        self.eval()
        hidden = None
        
        for _ in range(max_new_tokens):
            # 确保输入有合适的长度
            if idx.shape[1] > block_size:
                idx_cond = idx[:, -block_size:]
            else:
                idx_cond = idx
            
            # 前向传播
            logits, loss, hidden = self(idx_cond, hidden=hidden)
            
            # 只取最后一个时间步
            logits = logits[:, -1, :] / temperature  # (batch_size, vocab_size)
            
            # 可选的top-k过滤
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # 转换为概率
            probs = F.softmax(logits, dim=-1)
            
            # 采样下一个字符
            idx_next = torch.multinomial(probs, num_samples=1)
            
            # 追加到序列
            idx = torch.cat((idx, idx_next), dim=1)
        
        self.train()
        return idx

# 创建和训练LSTM模型
print("=== 训练LSTM Trigram模型 ===")
model = TrigramLSTMModel(vocab_size, n_embd, n_hidden, n_layers, dropout)
m = model.to(device)
print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.9)

# 训练循环
for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    
    xb, yb = get_batch('train')
    logits, loss, _ = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)  # 梯度裁剪
    optimizer.step()
    scheduler.step()

# 生成文本
print("\n" + "=" * 50)
print("LSTM生成的文本:")
print("=" * 50)
context = torch.tensor([encode("Th")], dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=200)[0].tolist()))