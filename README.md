# Training

A C# console utility for inspecting Nodchip trainer logs from Vafra NNUE training runs.

## Version history

- **1.0.0.0 and 2.0.0.0** generated Wolfram Mathematica scripts for plotting training progress.
- **10.0.0.0** switches to Google Charts and generates timestamped HTML reports. I am moving away from Mathematica and will use Google Charts for training reports going forward.

- **10.1.0.0** widens both charts and shows seven decimal places for validation loss and three for move accuracy in tooltips.

- **11.0.0.0** adds an optional quadratic fit for recent validation loss and identifies the lowest observed loss where the fitted trend is falling or flat. Reports also identify the Training.exe version that generated them.

ChatGPT implemented the entire Training utility in agentic mode, including coding, building and testing. Robert Jurjevic shaped the requirements, reviewed the reports and published the releases. This collaboration made it possible to iterate quickly on real training runs.

## Build and run

Build `Training.slnx` in Visual Studio with the .NET Framework 4.8 targeting pack. From the repository root in Git Bash, run:

```bash
./bin/Release/Training.exe 'C:\TrainingLogs\20060.txt'
```

The program prints the number of parsed samples, the lowest observed validation loss and its epoch, and the report path. Equal losses select the earliest epoch.

Each run of the utility creates a new HTML snapshot beside the input log. For example, `20070.txt` produces a name like `20070-20261201-143025Z.html`, with the generation time in UTC also shown in the report. Snapshots generated in the same second receive a numbered suffix. Open it in a browser or upload it to a static web server. The page includes the parsed data, and the browser needs access to Google Charts to draw the plots.

## Reading the report

The header reads the trainer identifier, validation set and planned epochs from the log when available. It labels the known Vafra layer layout as the flipped HalfKP 256x2-32-(32-1)x4 bucketed-tail architecture. For Vafra runs with one million FENs per epoch and an epoch count divisible by four, it estimates the Leela corpus size using the four-pass training convention.

The two plots show validation loss and move accuracy (%) against epoch. When the log confirms the conversion, both horizontal axes show that 1,000 epochs equal 1 billion FENs processed. The program reads the `valid loss` and `move accuracy` lines from each `PROGRESS (calc_loss)` block. An epoch with a validation loss and pending move accuracy still counts toward the minimum and appears on the loss plot. Its accuracy is shown as missing. The report does not check which network checkpoints were saved.

Use **Start epoch** and **End epoch** in multiples of 10 to set the visible range on both charts. **Full run** restores the recorded range. The lowest-loss summary covers the entire log.

Set the **Min** and **Max** for either vertical axis and select **Apply range**. Leave either limit blank for automatic scaling on that side. Enter move accuracy as a number from 0 to 100. **Full run** also resets both vertical axes to automatic.

## Preset ranges in report links

Append query parameters to a newly generated report URL to set its opening view. For example:

```text
20070-20261201-125734Z.html?start-epoch=0&end-epoch=6760&loss-min=0.025&loss-max=0.055&accuracy-min=26
```

The supported parameters are `start-epoch`, `end-epoch`, `loss-min`, `loss-max`, `accuracy-min`, and `accuracy-max`. Each is optional. The end defaults to the latest recorded epoch rounded up to a multiple of 10. The start defaults to three quarters of the configured fit window before the end, rounded down to a multiple of 10 and clamped to the start of the recorded range. With the fit disabled, the start defaults to the full recorded range. Omitted vertical bounds use automatic scaling. Invalid values are ignored, and reversed or equal bounds reset that axis to its default. Viewers can adjust the settings in the report after opening the link.

## Optional validation-loss fit

Training fits a quadratic through the latest 600 distinct recorded validation-loss epochs by default, corresponding to 6,000 epochs at the 10-epoch reporting cadence. To choose a different window, pass the epoch count as a second argument:

```bash
./bin/Release/Training.exe 'C:\TrainingLogs\20070.txt' 6000
```

Enter a multiple of 10 of at least 30, or use `0` to turn the fit off. The fit uses one point per epoch, taking the lowest loss if an epoch appears more than once. Gaps can make the fitted interval wider. If there are too few distinct epochs for the requested window, Training reports that the fit was skipped.

The console and HTML report summarize the fit. They show the slope at the overall minimum when it lies in the fitted interval and the lowest observed loss with a falling or flat fitted slope. A slope of up to 1e-12 loss units per 1,000 epochs counts as flat. The validation-loss chart shows the fit as a thin dashed line. Changing the chart range leaves the fit calculation unchanged.
