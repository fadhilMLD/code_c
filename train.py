
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from tkinter import Tk, filedialog
import numpy as np

def select_csv_file():
    root = Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select CSV file",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    return file_path

csv_file = select_csv_file()
if not csv_file:
    print("No file selected. Exiting...")
    exit()

df = pd.read_csv(csv_file)
print("\nColumns available in the dataset:\n", list(df.columns))

while True:
    input_cols_input = input("\nEnter input column names (comma separated): ").strip()
    
    if input_cols_input:
        input_cols = [col.strip() for col in input_cols_input.split(",")]
        input_cols = [col for col in input_cols if col in df.columns]
        
        if input_cols:
            break
        else:
            print("None of the entered columns exist in the dataset. Please try again.")
            print("Available columns:", list(df.columns))
    else:
        print("No columns specified. Using all numeric columns as input features.")
        import numpy as np
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        input_cols = numeric_cols
        break

print(f"Using {len(input_cols)} input columns")


if len(input_cols) < 19:
    print(f"Warning: Need 19 input columns but only got {len(input_cols)}. Using first 19 available columns.")
    input_cols = input_cols[:19]
elif len(input_cols) > 19:
    print(f"Warning: Expected 19 input columns but got {len(input_cols)}. Using first 19 columns.")
    input_cols = input_cols[:19]


while True:
    label_cols_input = input("\nEnter label column names (comma separated): ").strip()
    
    if label_cols_input:
        label_cols = [col.strip() for col in label_cols_input.split(",")]

        label_cols = [col for col in label_cols if col in df.columns]
        
        if label_cols:
            break
        else:
            print("None of the entered label columns exist in the dataset. Please try again.")
            print("Available columns:", list(df.columns))
    else:
        print("Error: You must specify at least one label column.")
        print("Available columns:", list(df.columns))

print(f"Using {len(label_cols)} label columns")

if len(label_cols) == 1 and 2 > 1:
    print(f"\nDetected single label column with 2 output neurons.")
    print("Automatically applying one-hot encoding to label column...")
    
    label_col_name = label_cols[0]
    unique_labels = df[label_col_name].unique()
    num_unique = len(unique_labels)
    
    print(f"Found {num_unique} unique classes in '{label_col_name}': {unique_labels}")
    
    if num_unique != 2:
        print(f"Warning: Number of unique classes ({num_unique}) doesn't match output neurons (2)")
        print(f"Using 2 output neurons as specified in the model architecture.")

    from sklearn.preprocessing import LabelEncoder, OneHotEncoder
    import warnings
    warnings.filterwarnings('ignore')

    label_encoder = LabelEncoder()
    integer_encoded = label_encoder.fit_transform(df[label_col_name])

    onehot_encoder = OneHotEncoder(sparse_output=False)
    onehot_encoded = onehot_encoder.fit_transform(integer_encoded.reshape(-1, 1))
    

    if onehot_encoded.shape[1] > 2:
        print(f"Truncating one-hot encoded output from {onehot_encoded.shape[1]} to 2 columns")
        onehot_encoded = onehot_encoded[:, :2]

    elif onehot_encoded.shape[1] < 2:
        print(f"Padding one-hot encoded output from {onehot_encoded.shape[1]} to 2 columns")
        padding = np.zeros((onehot_encoded.shape[0], 2 - onehot_encoded.shape[1]))
        onehot_encoded = np.concatenate([onehot_encoded, padding], axis=1)

    onehot_df = pd.DataFrame(
        onehot_encoded, 
        columns=[f'{label_col_name}_class_{i}' for i in range(2)]
    )

    label_cols = list(onehot_df.columns)
    df = pd.concat([df, onehot_df], axis=1)
    
    print(f"One-hot encoding complete. New label columns: {label_cols}")
    print(f"Label mapping: {dict(enumerate(label_encoder.classes_))}")


try:
    X = torch.tensor(df[input_cols].values, dtype=torch.float32)
    y = torch.tensor(df[label_cols].values, dtype=torch.float32)
    
    print(f"\nInput tensor shape: {X.shape}")
    print(f"Label tensor shape: {y.shape}")

    if torch.isnan(X).any() or torch.isinf(X).any():
        print("Warning: Input data contains NaN or infinite values")
    if torch.isnan(y).any() or torch.isinf(y).any():
        print("Warning: Label data contains NaN or infinite values")
        
except Exception as e:
    print(f"Error creating tensors: {e}")
    print("Please check your data types and column selections")
    exit()


class CustomModel(nn.Module):
    def __init__(self, input_size, output_size):
        super(CustomModel, self).__init__()
        self.linear_1 = nn.Linear(19, 64)
        self.linear_2 = nn.Linear(64, 32)
        self.output_3 = nn.Linear(32, 2)
    def forward(self, x):
        input_0 = x[:, 0:19]
        linear_1_out = self.linear_1(input_0)
        linear_1_out = torch.relu(linear_1_out)
        linear_2_out = self.linear_2(linear_1_out)
        linear_2_out = torch.relu(linear_2_out)
        output_3_out = self.output_3(linear_2_out)
        output_3_out = torch.softmax(output_3_out, dim=1)
        return output_3_out

def get_save_directory():
    """Open a directory dialog to select where to save the model"""
    root = Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    
    folder_path = filedialog.askdirectory(
        title="Select folder to save trained model"
    )
    
    root.destroy()
    return folder_path

def plot_loss_terminal(epoch_losses, width=60, height=15):
    """Plot loss graph in terminal using ASCII characters"""
    if not epoch_losses:
        return
    
    min_loss = min(epoch_losses)
    max_loss = max(epoch_losses)
    loss_range = max_loss - min_loss if max_loss != min_loss else 1
    

    graph = [[' ' for _ in range(width)] for _ in range(height)]
    

    for i, loss in enumerate(epoch_losses):
        x = int((i / (len(epoch_losses) - 1)) * (width - 1)) if len(epoch_losses) > 1 else 0
        y = height - 1 - int(((loss - min_loss) / loss_range) * (height - 1))
        if 0 <= x < width and 0 <= y < height:
            graph[y][x] = '●'
    

    for i in range(len(epoch_losses) - 1):
        x1 = int((i / (len(epoch_losses) - 1)) * (width - 1))
        x2 = int(((i + 1) / (len(epoch_losses) - 1)) * (width - 1))
        loss1 = epoch_losses[i]
        loss2 = epoch_losses[i + 1]
        y1 = height - 1 - int(((loss1 - min_loss) / loss_range) * (height - 1))
        y2 = height - 1 - int(((loss2 - min_loss) / loss_range) * (height - 1))

        if x1 != x2:
            for x in range(x1 + 1, x2):
                progress = (x - x1) / (x2 - x1)
                y = int(y1 + (y2 - y1) * progress)
                if 0 <= y < height and graph[y][x] == ' ':
                    graph[y][x] = '─'
    

    print("\n" + "="*70)
    print("Training Loss vs Epoch".center(70))
    print("="*70)
    print(f"Max Loss: {max_loss:.6f}  │")
    
    for row_idx, row in enumerate(graph):
        loss_val = max_loss - (row_idx / (height - 1)) * loss_range
        print(f"{loss_val:>10.4f}  │ {''.join(row)}")
    
    print(f"Min Loss: {min_loss:.6f}  │")
    print(" " * 13 + "└" + "─" * width)
    print(" " * 14 + "0" + " " * (width - len(str(len(epoch_losses)))) + str(len(epoch_losses)))
    print(" " * (width // 2) + "Epoch")
    print("="*70 + "\n")

def train_model(ModelClass, input_size, output_size, epochs=10, batch_size=32, lr=0.001):
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ModelClass(input_size, output_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)


    epoch_losses = []
    
    print("\n" + "="*70)
    print("Starting Training".center(70))
    print("="*70 + "\n")

    for epoch in range(epochs):
        running_loss = 0.0
        batch_count = 0

        for inputs, labels in loader:
            optimizer.zero_grad()
            outputs = model(inputs)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            batch_count += 1

        epoch_loss = running_loss / len(loader)
        epoch_losses.append(epoch_loss)
        

        progress = (epoch + 1) / epochs
        bar_length = 40
        filled_length = int(bar_length * progress)
        bar = '█' * filled_length + '░' * (bar_length - filled_length)
        
        print(f"\rEpoch [{epoch+1:>3}/{epochs}] {bar} {progress*100:>5.1f}% | Loss: {epoch_loss:.6f}", end='')

        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print()
            plot_loss_terminal(epoch_losses)
    
    print("\n" + "="*70)
    print("Training Complete!".center(70))
    print(f"Final Loss: {epoch_losses[-1]:.6f}".center(70))
    print("="*70 + "\n")


    save_dir = get_save_directory()
    
    if save_dir:
        model_path_pth = f"{save_dir}/trained_model.pth"
        model_path_pt = f"{save_dir}/trained_model_full.pt"
        
        torch.save(model.state_dict(), model_path_pth)
        torch.save(model, model_path_pt)
        
        print(f"✓ Model saved as '{model_path_pth}' and '{model_path_pt}'")

        loss_csv_path = f"{save_dir}/loss_history.csv"
        loss_df = pd.DataFrame({
            'epoch': list(range(1, len(epoch_losses) + 1)),
            'loss': epoch_losses
        })
        loss_df.to_csv(loss_csv_path, index=False)
        print(f"✓ Loss history saved as '{loss_csv_path}'")
    else:
        print("Save operation cancelled by user.")

    return model


if __name__ == "__main__":
    input_size = X.shape[1]
    output_size = y.shape[1] if len(y.shape) > 1 else 1
    trained_model = train_model(CustomModel, input_size, output_size, epochs=10, batch_size=32, lr=0.001)