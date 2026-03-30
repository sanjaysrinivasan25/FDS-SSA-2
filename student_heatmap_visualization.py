"""
Student Dataset Heatmap Visualization
This program loads a student dataset from a CSV file, cleans the data,
and generates a correlation matrix heatmap.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os


def load_dataset(csv_file_path):
    """
    Load the student dataset from a CSV file.
    
    Args:
        csv_file_path (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    try:
        # Check if file exists
        if not os.path.exists(csv_file_path):
            print(f"Error: File '{csv_file_path}' not found!")
            return None
        
        # Load the CSV file into a pandas DataFrame
        df = pd.read_csv(csv_file_path)
        print(f"Dataset loaded successfully! Shape: {df.shape}")
        print(f"\nColumn names: {list(df.columns)}")
        return df
    
    except Exception as e:
        print(f"Error loading file: {e}")
        return None


def clean_data(df):
    """
    Clean the dataset by handling missing values.
    
    Args:
        df (pd.DataFrame): Raw dataset
        
    Returns:
        pd.DataFrame: Cleaned dataset
    """
    # Display initial missing values
    print("\n--- Data Cleaning ---")
    print(f"Initial missing values:\n{df.isnull().sum()}")
    
    # Check if there are any missing values
    if df.isnull().sum().sum() > 0:
        print("\nHandling missing values...")
        # Fill missing values with the mean of each column
        df = df.fillna(df.mean(numeric_only=True))
        print("Missing values filled with column mean")
    else:
        print("No missing values found!")
    
    # Display data types
    print(f"\nData types:\n{df.dtypes}")
    
    # Display basic statistics
    print(f"\nBasic statistics:\n{df.describe()}")
    
    return df


def generate_correlation_matrix(df):
    """
    Generate a correlation matrix from the dataset.
    
    Args:
        df (pd.DataFrame): Cleaned dataset
        
    Returns:
        pd.DataFrame: Correlation matrix
    """
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=['number'])
    
    # Calculate the correlation matrix
    correlation_matrix = numeric_df.corr()
    
    print("\n--- Correlation Matrix ---")
    print(correlation_matrix)
    
    return correlation_matrix


def plot_heatmap(correlation_matrix):
    """
    Plot a correlation matrix as a heatmap with annotations.
    
    Args:
        correlation_matrix (pd.DataFrame): Correlation matrix to visualize
    """
    # Create a figure with appropriate size
    plt.figure(figsize=(10, 8))
    
    # Generate the heatmap
    sns.heatmap(
        correlation_matrix,
        annot=True,              # Show values inside boxes
        fmt='.2f',               # Format values to 2 decimal places
        cmap='coolwarm',         # Use coolwarm color map
        center=0,                # Center the color scale at 0
        square=True,             # Make cells square-shaped
        linewidths=0.5,          # Add gridlines
        cbar_kws={'label': 'Correlation Coefficient'}  # Label for colorbar
    )
    
    # Add title and labels
    plt.title('Student Dataset Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Features', fontsize=12, fontweight='bold')
    plt.ylabel('Features', fontsize=12, fontweight='bold')
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Display the plot
    plt.show()


def create_sample_dataset(output_path='student_data.csv'):
    """
    Create a sample student dataset CSV file for demonstration.
    
    Args:
        output_path (str): Path where to save the sample CSV file
    """
    import numpy as np
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create sample data
    num_students = 100
    data = {
        'Student_ID': range(1, num_students + 1),
        'Math': np.random.randint(40, 100, num_students),
        'Science': np.random.randint(45, 100, num_students),
        'English': np.random.randint(50, 100, num_students),
        'Attendance': np.random.uniform(60, 100, num_students).round(1),
        'Study_Hours': np.random.uniform(2, 10, num_students).round(1)
    }
    
    # Create DataFrame and introduce some missing values (optional)
    df = pd.DataFrame(data)
    
    # Add random missing values (about 5% of data)
    missing_percentage = 0.05
    for col in df.columns[1:]:  # Skip Student_ID
        missing_indices = np.random.choice(
            df.index, 
            size=int(len(df) * missing_percentage), 
            replace=False
        )
        df.loc[missing_indices, col] = np.nan
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Sample dataset created: '{output_path}'")
    return output_path


def main():
    """
    Main function to orchestrate the entire workflow.
    """
    print("=" * 60)
    print("STUDENT DATASET HEATMAP VISUALIZATION")
    print("=" * 60)
    
    # Option 1: Use an existing CSV file
    # Modify this path to your actual CSV file location
    csv_file_path = input("\nEnter the path to your CSV file (or press Enter to create a sample): ").strip()
    
    if not csv_file_path:
        # Create a sample dataset for demonstration
        print("\nCreating sample dataset...")
        csv_file_path = create_sample_dataset()
    
    # Load the dataset
    df = load_dataset(csv_file_path)
    if df is None:
        return
    
    # Clean the data
    df_cleaned = clean_data(df)
    
    # Generate correlation matrix
    correlation_matrix = generate_correlation_matrix(df_cleaned)
    
    # Plot the heatmap
    print("\nGenerating heatmap visualization...")
    plot_heatmap(correlation_matrix)
    
    print("\n" + "=" * 60)
    print("Visualization complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
