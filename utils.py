import matplotlib.pyplot as plt

def plot_training_loss(trainer, model_name):
    losses = []
    epochs = []
    training_steps = []
    for training_log in trainer.state.log_history:
        if 'loss' in training_log:
            losses.append(training_log["loss"])
            epochs.append(training_log['epoch'])
            training_steps.append(training_log['step'])

    plt.figure()
    plt.plot(epochs, losses)
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    #plt.show()
    plt.savefig(f"{model_name}_loss_epoch.png")

    plt.figure()
    plt.plot(training_steps, losses)
    plt.xlabel("Training steps")
    plt.ylabel("Training loss")
    #plt.show()
    plt.savefig(f"{model_name}_loss_steps.png")
