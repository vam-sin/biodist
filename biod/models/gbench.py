import torch.nn as nn


class gbenchCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, output_activation=None, first_channels: int = 16, kernel_size: int = 8, num_classes: int = 1, dropout: float = 0.0):
        super(gbenchCNN, self).__init__()

        self.first_channels = first_channels
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.cnn_model = nn.Sequential(
            nn.Conv1d(in_channels=embedding_dim, out_channels=first_channels, kernel_size=kernel_size, bias=True),
            nn.BatchNorm1d(first_channels),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),

            nn.Conv1d(in_channels=first_channels, out_channels=first_channels // 2, kernel_size=kernel_size, bias=True),
            nn.BatchNorm1d(first_channels // 2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),

            nn.Conv1d(in_channels=first_channels // 2, out_channels=first_channels // 4, kernel_size=kernel_size, bias=True),
            nn.BatchNorm1d(first_channels // 4),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),

            nn.AdaptiveAvgPool1d(1),

            nn.Flatten(),

        )
        self.num_classes = num_classes
        self.output_layer = nn.Sequential(
            nn.Linear(first_channels // 4, first_channels // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(first_channels // 4, num_classes)
        )

        if output_activation == 'softmax':
            self.output_activation = nn.Softmax()
        else:
            self.output_activation = None
    
    @property
    def hidden_features_size(self):
        return self.first_channels // 4

    def forward(self, x):
        x = self.embeddings(x)
        x = x.transpose(1, 2)
        last_latent = self.cnn_model(x)
        logits = self.output_layer(last_latent)

        if self.num_classes == 1: 
            preds = logits.squeeze()
        if self.output_activation:
            preds = self.output_activation(logits)
        return preds, logits, last_latent