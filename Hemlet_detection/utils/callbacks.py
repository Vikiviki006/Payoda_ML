"""Ultralytics training callbacks for custom metric monitoring and logging."""

from utils.logger import setup_logger

logger = setup_logger("Callbacks")


def on_train_epoch_end(trainer) -> None:
    """Callback function executed automatically at the end of each training epoch.

    Args:
        trainer: Active Ultralytics BaseTrainer instance.
    """
    epoch = trainer.epoch + 1
    total_epochs = trainer.epochs
    loss = trainer.loss_item if hasattr(trainer, "loss_item") else "N/A"
    logger.info(f"Epoch {epoch}/{total_epochs} Complete. Loss Metrics: {loss}")


def register_callbacks(model) -> None:
    """Attaches custom event callback functions to Ultralytics YOLO model.

    Args:
        model: Loaded YOLO Ultralytics model instance.
    """
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    logger.info("Custom training callbacks registered successfully.")