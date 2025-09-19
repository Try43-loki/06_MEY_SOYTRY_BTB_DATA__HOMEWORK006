import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from question import questions
from rich import print
from rich.console import Console
from rich.progress import Progress
import time
from rich.markdown import Markdown
from rich.align import Align
from rich.panel import Panel

console = Console()

# Load data
data = pd.read_csv('Pratice\decisionTree\major_observation.csv')
df = pd.DataFrame(data)

# Feature variables 
X = df.copy().drop(['Observation','Major'], axis=1)

# Target variable 
y = df['Major']

print("[bold magenta]Hello, [yellow]Rich[/yellow]![/bold magenta]")
# Encode feature column
encoder = LabelEncoder()
feature_columns = X.columns
for col in feature_columns:
    X[col] = X[col].map({"yes": 1, "no": 0})

# Encode target variable as well since it contains string values
y = encoder.fit_transform(y)

# Train model 
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the model
model = DecisionTreeClassifier(
    max_depth=5,
    criterion='gini',
    random_state=42
)
model.fit(X_train, y_train)

# User Interface
def user_interface():
    text = "Welcome to Recommendation System!"
    panel = Panel(
        Align(text, align="center"),
        style="green",         
        border_style="cyan" ,
        padding=(2, 3)         
    )
    console.print(panel)
    console.input("[pink]Press any key to continue...[/pink]")
    with Progress() as progress:
        task = progress.add_task("[yellow]Loading, please wait...[/yellow]", total=100)
        for i in range(100):
            time.sleep(0.01)
            progress.update(task, advance=1)
    print("[yellow]Please answer the following questions with 'yes' or 'no'[/yellow]")

# Brand Name
brand_name = Markdown("# Welcome to Recommendation system!")
console.print(Align(brand_name, align="center", width=50), style="bold cyan")

while True:
    user_responses = []
    print("[yellow]1. Get Major Recommendation [/yellow]")
    print("[red]2. Exit [/red]")
    
    choice = console.input("[cyan]Please choose an option (1 or 2): [/cyan]").lower()
    console.clear()


    if choice in ['1','2']:
        match choice:
            case '1':
                user_interface()
                for question in questions:
                    while True:
                        response = console.input(f"[green]{question}[/green] (yes/no): ").lower()
                        if response in ['yes', 'no']:
                            user_responses.append(1 if response == "yes" else 0)
                            break
                        else:
                            console.print("Input error! Please enter 'yes' or 'no'", style="red")
                
                def prepare_input(user_responses):
                    df = pd.DataFrame([user_responses], columns=feature_columns)
                    return df

                with Progress() as progress:
                    answer_prepare = prepare_input(user_responses)
                    task = progress.add_task("Processing...", total=100)

                    progress.update(task, description="Validating input...", completed=40)
                    prediction = model.predict(answer_prepare)
                    time.sleep(0.7)

                    progress.update(task, description="Analyzing input...", completed=60)
                    for i in range(60):
                        time.sleep(0.07)
                        progress.update(task, advance=1)
                    progress.update(task, description="Complete!", completed=100)
                
                console.print(f"Predicted Major: {encoder.inverse_transform(prediction).tolist()[0]}" ,style='bold green')
                console.print("Press any key to continue...", style="bold yellow")
                console.input()
                console.clear()
                continue
                
            case '2':
                console.print("Good bye!", style="green")
                exit()
    else:
        console.print("Input error! Please enter '1' or '2'", style="red")
