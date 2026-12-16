import os
import torch as pt
from collections.abc import Sequence
from typing import Tuple
from data.charloader import load_chars_from_file
from models.nn.rnn import RNN, LSTM
from vocab import START_TOKEN, END_TOKEN
def train_rnn(hidden_size: int = 128, num_epochs: int = 3) -> RNN:
    train_data: Sequence[Sequence[str]] = load_chars_from_file("./data/small")
    saved_model_path = "./rnn.model" if os.path.exists("./rnn.model") else None
    return RNN(train_data, hidden_size=hidden_size, num_epochs=num_epochs, saved_model_path=saved_model_path)
def dev_rnn(m: RNN) -> Tuple[int, int]:
    dev_data: Sequence[Sequence[str]] = load_chars_from_file("./data/dev")
    num_correct: int = 0
    total: int = 0
    with pt.no_grad():
        for dev_line in dev_data:
            q = m.start()
            for c_input, c_actual in zip([START_TOKEN] + dev_line, dev_line + [END_TOKEN]):
                q, p = m.step(q, m.vocab.numberize(c_input))
                c_predicted = m.vocab.denumberize(p.argmax().item())
                num_correct += int(c_predicted == c_actual)
                total += 1
    return num_correct, total
def train_lstm(hidden_size: int = 128, num_epochs: int = 3) -> LSTM:
    train_data: Sequence[Sequence[str]] = load_chars_from_file("./data/small")
    saved_model_path = "./lstm.model" if os.path.exists("./lstm.model") else None
    return LSTM(train_data, hidden_size=hidden_size, num_epochs=num_epochs, saved_model_path=saved_model_path)
def dev_lstm(m: LSTM) -> Tuple[int, int]:
    dev_data: Sequence[Sequence[str]] = load_chars_from_file("./data/dev")
    num_correct: int = 0
    total: int = 0
    with pt.no_grad():
        for dev_line in dev_data:
            q = m.start()
            for c_input, c_actual in zip([START_TOKEN] + dev_line, dev_line + [END_TOKEN]):
                q, p = m.step(q, m.vocab.numberize(c_input))
                c_predicted = m.vocab.denumberize(p.argmax().item())
                num_correct += int(c_predicted == c_actual)
                total += 1
    return num_correct, total
def test_lstm(m: LSTM) -> Tuple[int, int]:
    test_data: Sequence[Sequence[str]] = load_chars_from_file("./data/test")
    num_correct: int = 0
    total: int = 0
    with pt.no_grad():
        for test_line in test_data:
            q = m.start()
            for c_input, c_actual in zip([START_TOKEN] + test_line, test_line + [END_TOKEN]):
                q, p = m.step(q, m.vocab.numberize(c_input))
                c_predicted = m.vocab.denumberize(p.argmax().item())
                num_correct += int(c_predicted == c_actual)
                total += 1
    return num_correct, total
def main():
    lstm_model = train_lstm()
    num_correct, total = dev_lstm(lstm_model)
    accuracy = num_correct / total
    print(f"the LSTM development accuracy: {accuracy:.4f} !")
    pt.save(lstm_model.state_dict(), "./lstm.model")
    num_correct, total = test_lstm(lstm_model)
    test_accuracy = num_correct / total
    print(f"the LSTM test accuracy is {test_accuracy:.4f} !")
if __name__ == "__main__":
    main()
