import torch
import torch.nn as nn



class GRUAutoencoder(nn.Module):
    def __init__(self, vocab_size, input_size, hidden_size1, hidden_size2, dropout_value):
        super(GRUAutoencoder, self).__init__()

        self.embedding = nn.Embedding(vocab_size, input_size)

        self.encoder_rnn1 = nn.GRU(input_size, hidden_size1, dropout=dropout_value, batch_first=True)
        self.encoder_rnn2 = nn.GRU(hidden_size1, hidden_size2, dropout=dropout_value, batch_first=True)

        self.decoder_rnn1 = nn.GRU(hidden_size2, hidden_size1, dropout=dropout_value, batch_first=True)
        self.decoder_rnn2 = nn.GRU(hidden_size1, input_size, dropout=dropout_value, batch_first=True)

        self.decoder_output = nn.Linear(input_size, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.encoder_rnn1(x)
        x, _ = self.encoder_rnn2(x)

        x, _ = self.decoder_rnn1(x)
        x, _ = self.decoder_rnn2(x)
        x = self.decoder_output(x)
        return x


class TransformerAutoencoder(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_encoder_layers, num_decoder_layers):
        super(TransformerAutoencoder, self).__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            batch_first=True
        )

        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, src):
        src = self.embedding(src)

        output = self.transformer(src, src)

        output = self.fc(output)

        return output
