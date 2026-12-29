# =====================================================================================
#  SETTINGS. This is the only place where you change something.
#
#  One value          EMBEDDING_SIZE = 64             the model runs with 64
#  Many values        EMBEDDING_SIZE = 64, 128, 256   the FIRST value is the start value.
#                                                     The other values are tested one after another.
#                                                     Only one setting is changed at a time.
#  The best value of every setting is found automatically, for every method.
# =====================================================================================

# ---------------------------------------------------------------- 1. What do you want to run?
DATASET   = "baby"              # "baby", "home", "electronics"        many: "baby", "home", "electronics"
METHODS   = "rating", "ranking", "combined"
                                # Every method has its own training, its own best values and its own top 20 list:
                                # "rating"   = learns the stars. Top 20 = the highest predicted ratings
                                # "ranking"  = learns which products suit the user. Top 20 = the most suitable products
                                # "combined" = learns both together. Top 20 = the highest suitability x predicted rating
ONLY_DATA = False               # True = only prepare the dataset and make the dataset package. No training

# ---------------------------------------------------------------- 2. Settings of the model. Their best values are found first
EMBEDDING_SIZE = 64, 128, 256, 512, 1024
BATCH_SIZE     = 2048, 128, 256, 512, 1024
RING_DEPTH     = 3, 5, 6, 8, 9
EPOCHS         = 1, 5, 10, 15, 20, 25, 30, 40, 50      # the largest number is the limit. The table shows the result after each of them

LEARNING_RATE  = 0.001          # many values are possible here, too: 0.001, 0.0005, 0.005
DROPOUT        = 0.2            # many: 0.2, 0.1, 0.3
LAYERS         = [128, 64, 16, 8]        # the four fully connected layers.  many: [128, 64, 16, 8], [256, 128, 64, 32]

EARLY_STOPPING = True           # True  = the best epoch is found with the validation reviews (recommended)
                                # False = only the epochs of the list EPOCHS are compared
SEED           = 42             # many: 42, 43, 44 = the best model of every method is trained three times (average and spread)

# ---------------------------------------------------------------- 3. Which Transformer is switched off, to see how much it helps?
WITHOUT = "category", "quality", "hop"          # one at a time, with the best values.  () = nothing is switched off

# ---------------------------------------------------------------- 4. Normally no change
MAX_HOURS     = None            # the program stops after this many hours and can be continued later. None = no limit
OUTPUT_FOLDER = "output"        # all results are saved here
INPUT_FOLDER  = "input"         # optional: finished files of an earlier run
