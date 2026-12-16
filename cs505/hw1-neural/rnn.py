import torch as pt
import torch.nn as nn
import torch.optim as optim
from collections.abc import Sequence, Mapping
from typing import Tuple
from lm import LM, StateType
from vocab import Vocab, START_TOKEN, END_TOKEN
class RNN(nn.Module):
    def __init__(self, data: Sequence[Sequence[str]], hidden_size: int = 128, num_epochs: int = 3,
                 saved_model_path: str = None):
        super().__init__()
        self.vocab = Vocab()
        self.hidden_size = hidden_size

        for line in data:
            for w in list(line) + [END_TOKEN]:
                self.vocab.add(w)
        self.embedding = nn.Embedding(len(self.vocab), hidden_size)
        self.rnn_cell = nn.RNNCell(hidden_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, len(self.vocab))
        if saved_model_path:
            self.load_state_dict(pt.load(saved_model_path))
        else:
            self.train_model(data, num_epochs)
    def start(self) -> StateType:
        return pt.zeros(1, self.hidden_size, requires_grad=True)
    def step(self, q: StateType, w_idx: int) -> Tuple[StateType, pt.Tensor]:
        embed = self.embedding(pt.tensor([w_idx]))
        new_state = self.rnn_cell(embed, q.detach())
        logits = self.output_layer(new_state)
        log_probs = pt.log_softmax(logits, dim=-1).squeeze()
        return new_state, log_probs
    def train_model(self, data, num_epochs):
        optimizer = optim.Adam(self.parameters(), lr=3e-3)
        loss_fn = nn.CrossEntropyLoss()
        for epoch in range(num_epochs):
            total_loss = 0
            for line in data:
                loss = 0.
                q = self.start()
                for c_in, c_out in zip([START_TOKEN] + line, line + [END_TOKEN]):
                    q, log_probs = self.step(q, self.vocab.numberize(c_in))
                    target = pt.tensor([self.vocab.numberize(c_out)], dtype=pt.long)
                    loss += loss_fn(log_probs.unsqueeze(0), target)
                optimizer.zero_grad()
                loss.backward()
                pt.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
                optimizer.step()
                total_loss += loss.item()
            print(f"the epoch {epoch + 1} loss is {total_loss:.4f}")
        pt.save(self.state_dict(), "./rnn.model")
class LSTM(nn.Module):
    def __init__(self, data: Sequence[Sequence[str]], hidden_size: int = 128, num_epochs: int = 3,
                 saved_model_path: str = None):
        super().__init__()
        self.vocab = Vocab()
        self.hidden_size = hidden_size

        for line in data:
            for w in list(line) + [END_TOKEN]:
                self.vocab.add(w)

        self.embedding = nn.Embedding(len(self.vocab), hidden_size)
        self.lstm_cell = nn.LSTMCell(hidden_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, len(self.vocab))

        if saved_model_path:
            self.load_state_dict(pt.load(saved_model_path))
        else:
            self.train_model(data, num_epochs)
    def start(self) -> StateType:
        return (pt.zeros(1, self.hidden_size, requires_grad=True),
                pt.zeros(1, self.hidden_size, requires_grad=True))

    def step(self, q: StateType, w_idx: int) -> Tuple[StateType, pt.Tensor]:
        h, c = q
        embed = self.embedding(pt.tensor([w_idx]))
        new_h, new_c = self.lstm_cell(embed, (h.detach(), c.detach()))
        logits = self.output_layer(new_h)
        log_probs = pt.log_softmax(logits, dim=-1).squeeze()
        return (new_h, new_c), log_probs
    def train_model(self, data, num_epochs):
        optimizer = optim.Adam(self.parameters(), lr=3e-3)
        loss_fn = nn.CrossEntropyLoss()
        for epoch in range(num_epochs):
            total_loss = 0
            for line in data:
                loss = 0.
                q = self.start()
                for c_in, c_out in zip([START_TOKEN] + line, line + [END_TOKEN]):
                    q, log_probs = self.step(q, self.vocab.numberize(c_in))
                    target = pt.tensor([self.vocab.numberize(c_out)], dtype=pt.long)
                    loss += loss_fn(log_probs.unsqueeze(0), target)
                optimizer.zero_grad()
                loss.backward()
                pt.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
                optimizer.step()
                total_loss += loss.item()
            print(f"the epoch {epoch + 1} loss is {total_loss:.4f}")
        pt.save(self.state_dict(), "./lstm.model")
