"""Interactive console interface for the multilayer perceptron."""

from .exceptions import InvalidInputError, MismatchedDataError, PracticeError
from .manager import DatasetManager
from .models import NeuralNetwork


def require_model(model):
    """Reject operations when no model has been created or loaded."""
    if model is None:
        raise InvalidInputError("Create or load a network first.")
    return model


def show_history(history):
    """Display a compact text-based loss chart without extra dependencies."""
    if not history:
        raise InvalidInputError("Train the network first.")
    maximum = max(max(history), 1e-12)
    stride = max(1, len(history) // 10)
    indices = sorted(set(range(0, len(history), stride)) | {len(history) - 1})
    for index in indices:
        bar = "#" * max(1, round(30 * history[index] / maximum))
        print(f"{index + 1:>5}  {history[index]:.6f}  {bar}")


def main():
    """Run the menu until the user chooses exit or closes standard input."""
    network, dataset = None, None
    menu = (
        "\n1 Create network | 2 Load CSV | 3 Train | 4 Predict\n"
        "5 Save/load | 6 Loss chart | 7 Exit"
    )
    while True:
        try:
            print(menu)
            choice = input("Choice: ").strip()
            if choice == "1":
                sizes = [int(value) for value in
                         input("Layer sizes (e.g. 2,8,1): ").split(",")]
                activation = input("Activation (relu/sigmoid): ").strip()
                network = NeuralNetwork(sizes, activation)
                print(f"Created: {network.sizes}, activation={activation}")
            elif choice == "2":
                path = input("CSV path: ").strip()
                ratio = float(input("Train ratio (e.g. 0.8): "))
                candidate = DatasetManager().load(path, ratio)
                if network and candidate.train_x.shape[1] != network.sizes[0]:
                    raise MismatchedDataError(
                        "CSV and network dimensions differ."
                    )
                dataset = candidate
                print(f"Loaded: {len(dataset.features)} rows; "
                      f"train={len(dataset.train_x)}, "
                      f"test={len(dataset.test_x)}")
            elif choice == "3":
                require_model(network)
                if dataset is None:
                    raise InvalidInputError("Load a dataset first.")
                rate = float(input("Learning rate: "))
                epochs = int(input("Epochs: "))
                batch = int(input("Batch size: "))
                if network.history and (
                    (network.mean != dataset.mean).any() or
                    (network.scale != dataset.scale).any()
                ):
                    raise MismatchedDataError(
                        "Create a new network for a different scaler."
                    )
                network.set_scaler(dataset.mean, dataset.scale)
                network.train(
                    dataset.train_x, dataset.train_y, rate, epochs, batch
                )
                loss, accuracy = network.evaluate(
                    dataset.test_x, dataset.test_y
                )
                print(f"Test loss={loss:.6f}; accuracy={accuracy:.2%}")
            elif choice == "4":
                require_model(network)
                mode = input("manual or csv: ").strip()
                if mode == "manual":
                    values = input("Features separated by commas: ")
                    features = [[float(v) for v in values.split(",")]]
                elif mode == "csv":
                    path = input("Feature CSV path: ")
                    features = DatasetManager.read_csv(path)
                else:
                    raise InvalidInputError("Use manual or csv.")
                probabilities, labels = network.predict(features)
                for index, (prob, label) in enumerate(
                    zip(probabilities[:, 0], labels[:, 0]), start=1
                ):
                    print(f"Row {index}: probability={prob:.6f}, "
                          f"class={label}")
            elif choice == "5":
                operation = input("save or load: ").strip()
                path = input("JSON path: ").strip()
                if operation == "save":
                    require_model(network).save(path)
                    print(f"Saved: {path}")
                elif operation == "load":
                    network = NeuralNetwork.load(path)
                    if (dataset and network.sizes[0]
                            != dataset.train_x.shape[1]):
                        dataset = None
                    print(f"Loaded model: {network.sizes}, "
                          f"{network.activation}")
                else:
                    raise InvalidInputError("Use save or load.")
            elif choice == "6":
                show_history(require_model(network).history)
            elif choice == "7":
                print("Exit.")
                return
            else:
                raise InvalidInputError("Choose a menu number from 1 to 7.")
        except ValueError as error:
            print(f"ERROR: {InvalidInputError(str(error))}")
        except PracticeError as error:
            print(f"ERROR: {type(error).__name__}: {error}")
        except (EOFError, KeyboardInterrupt):
            print("\nExit.")
            return


if __name__ == "__main__":
    main()

