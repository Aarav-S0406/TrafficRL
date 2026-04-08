import matplotlib.pyplot as plt

def plot_rewards(rewards):
    plt.figure(figsize=(10, 4))
    plt.plot(rewards, color="#448aff", linewidth=1.5)
    plt.xlabel("Episodes")
    plt.ylabel("Total Reward")
    plt.title("Training Progress")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
