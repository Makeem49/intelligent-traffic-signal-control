import torch
import torch.nn as nn


class TrafficLSTM(nn.Module):
    """
    Many-to-many traffic forecaster.

    Input:
        Historical traffic + signal information
        Shape: (batch, history, input_size)

    Output:
        Future traffic variables only
        Shape: (batch, horizon, output_size)
    """

    def __init__(
        self,
        input_size,
        output_size,
        hidden_size=64,
        num_layers=2,
        horizon=6,
        dropout=0.1,
    ):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size
        self.horizon = horizon

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(
                hidden_size,
                horizon * output_size,
            ),
        )

    def forward(self, x):
        """
        x:
            (batch, history, input_size)

        returns:
            (batch, horizon, output_size)
        """

        _, (h, _) = self.lstm(x)

        # Final hidden state from the final LSTM layer
        last = h[-1]

        output = self.head(last)

        return output.view(
            x.shape[0],
            self.horizon,
            self.output_size,
        )