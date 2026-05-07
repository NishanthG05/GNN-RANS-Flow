"""
Data Utilities for Graph Neural Network Training

This module provides utility functions for loading, processing, and normalizing data used in training a Graph Neural Network (GNN) for computational fluid dynamics simulation.

Functions:

1. load_pkl_data(pickled_files: list) -> tuple:
   Loads pickled simulation data and returns the loaded data, case numbers, Ub values, Reb values, AR values, and Hp values.

2. write_csv_file(case_numbers: list, obstacle_types: list, filename: str) -> None:
   Writes case numbers and obstacle types to a CSV file.

3. split_dataset(pyg_graph_dict: dict, train_ratio: float = 0.8, val_ratio: float = 0.1) -> tuple:
   Splits the PyG graph dictionary into train, validation, and test datasets based on the provided ratios.

4. calculate_range(tensor: torch.Tensor) -> tuple:
   Calculates the minimum and maximum values along each dimension of a tensor.

5. print_dataset_range(dataset_dict: dict, name: str = 'default') -> None:
   Prints the range of values in the dataset.

623. get_std_normalization_stats(train_dataset_dict: dict) -> list:
   Calculates the mean and standard deviation for each feature dimension in the training dataset and exports the normalization statistics to a CSV file.

24. std_normalize_dataset(norm_stats: list, train_dataset_dict: dict, val_dataset_dict: dict, test_dataset_dict: dict) -> tuple:
   Normalizes the dataset using the provided mean and standard deviation statistics.

25. read_std_normalization_stats(file_path: str = './data/std_normalization_stats.csv') -> list:
   Reads the mean and standard deviation statistics from a CSV file.

26. inverse_std_normalize_prediction_graph(prediction_graph: torch_geometric.data.Data, norm_stats: list) -> torch_geometric.data.Data:
   Inverse normalizes the prediction graph using the provided mean and standard deviation.

27. std_normalize_input_graph(input_graph: torch_geometric.data.Data, norm_stats: list) -> torch_geometric.data.Data:
   Normalizes the input graph using the provided mean and standard deviation.

Author: Sankalp Jena
Date: 29 July 2023
"""


# Default libraries
import pickle
import csv

# Project libraries
import torch
import torch_geometric
from torch_geometric.data import Data

# User libraries
from lib.log import logs

# Set the random seed value globally
torch_geometric.seed_everything(seed=2112)

def load_pkl_data(pickled_files, obstacle_type='default'):
    """
    Loads pickled simulation data and returns the loaded data, case numbers, Ub values, Reb values, AR values, and Hp values.

    Args:
        pickled_files (list): List of file paths of pickled files.

    Returns:
        tuple: A tuple containing the pickled data (list), case numbers (list), Ub values (list), Reb values (list),
        AR/theta values (list), and Hp values (list).
    """
    pickled_data = []  # List to store the loaded pickled data
    case_num = []  # List to store the extracted case numbers
    ub_value = []  # List to store the extracted Ub values
    reb_value = []  # List to store the extracted Reb values
    ar_theta_value = []  # List to store the extracted AR values
    hp_value = []  # List to store the extracted Hp values

    # Iterate over the pickled files
    for file_path in pickled_files:
        with open(file_path, "rb") as f:
            pickled_data.append(pickle.load(f))

        # file_path is PosixPath, convert to string for manipulation
        file_path = str(file_path)

        # Extract case number from the file name
        case_number = file_path.split("case_")[1].split("_ub")[0]
        case_num.append(case_number)

        # Extract Ub value from the file name
        ub = file_path.split("_ub_")[1].split("_reb")[0]
        ub_value.append(ub)

        # Extract Reb value from the file name
        reb = file_path.split("_reb_")[1].split("_ar")[0]
        reb_value.append(reb)

        if obstacle_type=='triangle':
            # Extract theta value from the file name
            theta = file_path.split("_theta_")[1].split("_hp")[0]
            ar_theta_value.append(theta)
        else:
            # Extract AR value from the file name
            ar = file_path.split("_ar_")[1].split("_hp")[0]
            ar_theta_value.append(ar)

        # Extract Hp value from the file name
        hp = file_path.split("_hp_")[1].split(".pkl")[0]
        hp_value.append(hp)

    return pickled_data, case_num, ub_value, reb_value, ar_theta_value, hp_value

def write_csv_file(case_numbers, obstacle_types, filename):
	"""
	Writes case numbers and obstacle types to a CSV file.

	Args:
	    case_numbers (list): List of case numbers.
	    obstacle_types (list): List of obstacle types.
	    filename (str): Name of the CSV file to write.

	Returns:
	    None
	"""
	with open(filename, mode='w') as file:
	    writer = csv.writer(file)
	    writer.writerow(["obstacle_type", "case_number"])  # Write header row
	    for case_number, obstacle_type in zip(case_numbers, obstacle_types):
	        writer.writerow([obstacle_type, case_number])  # Write obstacle type and case number row



def split_dataset(pyg_graph_dict, train_ratio=0.9, val_ratio=0.05, test_ratio=0.05):
    """
    Splits the PyG graph dictionary into train, validation, and test datasets based on the provided ratios.
    Also writes the case numbers, obstacle types, and Ub values of each dataset to separate CSV files.

    Args:
        pyg_graph_dict (dict): Dictionary containing PyG graphs as values and case numbers as keys.
        train_ratio (float, optional): Ratio of train dataset size. Defaults to 0.8.
        val_ratio (float, optional): Ratio of validation dataset size. Defaults to 0.1.

    Returns:
        tuple: Tuple containing train, validation, and test dataset dictionaries.
    """
    # Extract the case numbers and obstacle types from the dictionary keys
    case_numbers = [key[1] for key in pyg_graph_dict.keys()]
    obstacle_types = [key[0] for key in pyg_graph_dict.keys()]

    # Define the sizes for train, validation, and test sets
    total_size = len(case_numbers)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size

    # Split the case numbers and obstacle types into train, validation, and test sets
    train_case_numbers = case_numbers[:train_size]
    train_obstacle_types = obstacle_types[:train_size]
    val_case_numbers = case_numbers[train_size:train_size + val_size]
    val_obstacle_types = obstacle_types[train_size:train_size + val_size]
    test_case_numbers = case_numbers[train_size + val_size:]
    test_obstacle_types = obstacle_types[train_size + val_size:]

    # Write the case numbers, obstacle types, and Ub values to CSV files
    write_csv_file(train_case_numbers, train_obstacle_types, './data/train_dataset.csv')
    write_csv_file(val_case_numbers, val_obstacle_types, './data/val_dataset.csv')
    write_csv_file(test_case_numbers, test_obstacle_types, './data/test_dataset.csv')

    # Return the split dictionaries with obstacle_type included
    train_dataset_dict = {key: pyg_graph_dict[key] for key in zip(train_obstacle_types, train_case_numbers)}
    val_dataset_dict = {key: pyg_graph_dict[key] for key in zip(val_obstacle_types, val_case_numbers)}
    test_dataset_dict = {key: pyg_graph_dict[key] for key in zip(test_obstacle_types, test_case_numbers)}

    logs.info('Data set is split into %s training set, %s validation set, and %s test set!\n',
              train_size, val_size, test_size)

    return train_dataset_dict, val_dataset_dict, test_dataset_dict

def calculate_range(tensor):
    """
    Calculates the minimum and maximum values along each dimension of a tensor.

    Args:
        tensor (torch.Tensor): Input tensor.

    Returns:
        tuple: Tuple containing the minimum and maximum values along each dimension.
    """
    min_value = tensor.min(dim=0).values.numpy()
    max_value = tensor.max(dim=0).values.numpy()
    return min_value, max_value

def print_dataset_range(dataset_dict, name='default'):
    """
    Prints the range of values in the dataset.

    Args:
        dataset_dict (dict): Dictionary containing the dataset.
        name (str): Name of the dataset.

    Returns:
        None
    """
    x_dataset = torch.cat([element.x for element in dataset_dict.values()], dim=0)
    y_dataset = torch.cat([element.y for element in dataset_dict.values()], dim=0)

    min_value_x, max_value_x = calculate_range(x_dataset)
    min_value_y, max_value_y = calculate_range(y_dataset)

    logs.info('Dataset: %s', name)
    logs.info('(pos_x, pos_y, node_tag) : [%s, %s]x[%s, %s]x[%s, %s]!',
              min_value_x[0], max_value_x[0], min_value_x[1], max_value_x[1],
              min_value_x[2], max_value_x[2])
    # model with 3 outputs
    if (min_value_y.shape[0] == 3):
        logs.info('(ux, uy, wss) : [%s, %s]x[%s, %s]x[%s, %s]!\n',
                  min_value_y[0], max_value_y[0], min_value_y[1], max_value_y[1], min_value_y[2], max_value_y[2])
    
    # model with 1 outputs
    else: 
        logs.info('(tau_yx) : [%s, %s]!\n',
                  min_value_y[0], max_value_y[0])

def get_std_normalization_stats(train_dataset_dict):
    """
    Calculates the mean and standard deviation for each feature dimension in the training dataset
    and exports the normalization statistics to a CSV file.
    """
    # Calculate Mean/Std of Data.x
    x_train = [element.x for element in train_dataset_dict.values()]
    x_train = torch.cat(x_train, dim=0)
    
    mean_x = x_train.mean(dim=0)
    std_x = x_train.std(dim=0)
    # Avoid division by zero
    std_x[std_x < 1e-8] = 1.0
    
    # Calculate Mean/Std of Data.y
    y_train = [element.y for element in train_dataset_dict.values()] 
    y_train = torch.cat(y_train, dim=0)
    mean_y = y_train.mean(dim=0)
    std_y = y_train.std(dim=0)
    std_y[std_y < 1e-8] = 1.0
    
    stats = {
        'mean_x': mean_x.tolist(),
        'std_x': std_x.tolist(),
        'mean_y': mean_y.tolist(),
        'std_y': std_y.tolist()
    }

    csv_file_path = './data/std_normalization_stats.csv'
    with open(csv_file_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=stats.keys())
        writer.writeheader()
        writer.writerow(stats)
    
    norm_stats = [mean_x, std_x, mean_y, std_y]
    return norm_stats

def std_normalize_dataset(norm_stats, train_dataset_dict, val_dataset_dict, test_dataset_dict):
    """
    Normalizes the dataset using Mean/Std scaling (Z-score).
    """
    mean_x, std_x, mean_y, std_y = norm_stats
    
    # Normalize feature vector (Data.x)
    for element in train_dataset_dict.values():
        element.x = (element.x - mean_x) / std_x

    for element in val_dataset_dict.values():
        element.x = (element.x - mean_x) / std_x

    for element in test_dataset_dict.values():
        element.x = (element.x - mean_x) / std_x

    # Normalize target vector (Data.y)
    for element in train_dataset_dict.values():
        element.y = (element.y - mean_y) / std_y

    for element in val_dataset_dict.values():
        element.y = (element.y - mean_y) / std_y

    for element in test_dataset_dict.values():
        element.y = (element.y - mean_y) / std_y

    logs.info('Dataset z-score normalized using stats in ./data/std_normalization_stats.csv!')
    return train_dataset_dict, val_dataset_dict, test_dataset_dict

def read_std_normalization_stats(file_path='./data/std_normalization_stats.csv'):
    """Reads mean/std stats from CSV."""
    with open(file_path, 'r') as file:
        csv_reader = csv.reader(file)
        next(csv_reader) # header
        stats = next(csv_reader)
        
        mean_x = [float(v) for v in stats[0].strip('[]').split(',')]
        std_x = [float(v) for v in stats[1].strip('[]').split(',')]
        mean_y = [float(v) for v in stats[2].strip('[]').split(',')]
        std_y = [float(v) for v in stats[3].strip('[]').split(',')]

    return [mean_x, std_x, mean_y, std_y]

def inverse_std_normalize_prediction_graph(prediction_graph, norm_stats):
    """Inverse Z-score normalization."""
    mean_x, std_x, mean_y, std_y = norm_stats
    
    mx = torch.tensor(mean_x, dtype=torch.float32)
    sx = torch.tensor(std_x, dtype=torch.float32)
    prediction_graph.x = prediction_graph.x * sx + mx

    my = torch.tensor(mean_y, dtype=torch.float32)
    sy = torch.tensor(std_y, dtype=torch.float32)
    prediction_graph.y = prediction_graph.y * sy + my

    return prediction_graph

def std_normalize_input_graph(input_graph, norm_stats):
    """Normalize a single graph using mean/std."""
    mean_x, std_x, mean_y, std_y = norm_stats
    mx = torch.tensor(mean_x, dtype=torch.float32)
    sx = torch.tensor(std_x, dtype=torch.float32)
    my = torch.tensor(mean_y, dtype=torch.float32)
    sy = torch.tensor(std_y, dtype=torch.float32)

    X = (input_graph.x - mx) / sx
    Y = (input_graph.y - my) / sy

    return Data(x=X, edge_index=input_graph.edge_index, y=Y)