import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from .model import create_model


class FederatedClient:

    def __init__(
        self,
        client_id,
        X_train,
        y_train,
        input_size=66,
        batch_size=512,
        local_epochs=2,
        learning_rate=0.01
    ):

        self.client_id = client_id

        self.X_train = torch.tensor(
            np.asarray(X_train, dtype=np.float32),
            dtype=torch.float32
        )

        self.y_train = torch.tensor(
            np.asarray(y_train, dtype=np.int64),
            dtype=torch.long
        )

        self.input_size = input_size
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate

        self.control_local = None

        self.dataset = TensorDataset(
            self.X_train,
            self.y_train
        )

    def train(
        self,
        global_state,
        global_control,
        round_number
    ):

        model = create_model(
            input_size=self.input_size,
            num_classes=3
        )

        model.load_state_dict(global_state)
        model.train()

        # Initialisation du controle local au premier round
        if self.control_local is None:
            self.control_local = {
                name: torch.zeros_like(value)
                for name, value in global_control.items()
            }

        old_local_control = {
            name: value.detach().clone()
            for name, value in self.control_local.items()
        }

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=self.learning_rate
        )

        criterion = nn.CrossEntropyLoss()

        generator = torch.Generator()
        generator.manual_seed(42 + self.client_id * 1000 + round_number)

        loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0
        )

        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        total_steps = 0

        # Entrainement local avec correction SCAFFOLD
        for epoch in range(self.local_epochs):

            for X_batch, y_batch in loader:

                optimizer.zero_grad()

                outputs = model(X_batch)

                loss = criterion(outputs, y_batch)

                loss.backward()

                # Correction du gradient : grad - c_i + c
                with torch.no_grad():

                    for name, parameter in model.named_parameters():

                        if parameter.grad is not None:

                            parameter.grad.sub_(
                                self.control_local[name]
                            )

                            parameter.grad.add_(
                                global_control[name]
                            )

                optimizer.step()

                total_loss += loss.item() * len(y_batch)

                predictions = outputs.argmax(dim=1)

                total_correct += (
                    predictions == y_batch
                ).sum().item()

                total_samples += len(y_batch)
                total_steps += 1

        # Calcul du nouveau controle local (SCAFFOLD Option II)
        new_model_state = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        new_control = {}

        denominator = total_steps * self.learning_rate

        if denominator == 0:
            raise ValueError("Aucune iteration d'entrainement effectuee.")

        for name in self.control_local:

            new_control[name] = (
                old_local_control[name]
                - global_control[name]
                + (
                    global_state[name] - new_model_state[name]
                ) / denominator
            ).detach().clone()

        self.control_local = new_control

        return {
            "model_state": new_model_state,
            "train_loss": total_loss / total_samples,
            "train_accuracy": total_correct / total_samples,
            "num_examples": total_samples,
            "num_steps": total_steps
        }
