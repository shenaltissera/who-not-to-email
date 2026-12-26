# Who should not get the marketing email?

Most marketing models predict who will buy. But many of those people would have bought anyway. I used a real randomised test on 64,000 customers to find who an email actually *changes*, and compared uplift models with normal targeting and with a one-line rule.

**For the women's email, the uplift model kept 82% of the extra visits while emailing half the list (average of 40 random splits). A normal "likely to visit" model kept 58%. But the uplift model didn't beat one simple rule, which kept 81%: send the women's email to people who have bought womenswear.**

![Extra visits by past purchase](images/uplift_by_buyer.png)

## Why it matters

Every unnecessary email uses up some of a customer's patience. Knowing who responds *because of* the email shows where to spend that contact. It also shows when a complicated model isn't needed.

## Results

The tables use 32,000 test customers the models never saw. The repeated-split results come after them.

**Who responds?** Extra visits per 100 emails, with 95% intervals.

| Bought in the past year | Women's email | Men's email |
|---|---|---|
| Womenswear only | +7.3 (6.0 to 8.7) | +6.9 (5.5 to 8.2) |
| **Menswear only** | **+1.0 (-0.2 to 2.2)** | +6.9 (5.6 to 8.3) |
| Both | +9.0 (5.5 to 12.5) | +14.8 (11.2 to 18.4) |

**Who ranks customers best?** Qini area: extra visits per 1,000 customers compared with random targeting, averaged over every list size. Higher is better.

| Method | Women's email | Men's email |
|---|---|---|
| One-line rule (bought womenswear) | **8.97** (6.32 to 11.62) | 0.48 (-2.36 to 3.03) |
| Uplift model (linear DR-learner) | 8.07 (5.71 to 10.48) | 1.35 (-1.42 to 4.16) |
| Normal response model | 3.03 (0.45 to 5.54) | **4.54** (1.89 to 7.14) |

- **Women's email:** the uplift model clearly beats the response model (+5.05, interval 1.68 to 8.54). It doesn't beat the rule (-0.90, interval -2.70 to 0.95).
- **Men's email:** the uplift model is no better than random. This email works on almost everyone, so there is little to learn.
- **Best action:** the men's email to everyone gets 18.3 visits per 100 customers. The model's mix of emails gets 18.7, but that gap could be noise (+0.41, interval -0.10 to 0.92), and it shrinks to +0.08 on average over 40 splits.

![Targeting curves](images/targeting_curves.png)

**Was it a lucky split?** Partly. I repeated the whole train-and-test process on 40 random splits:

| Women's email, emailing half the list | Average uplift kept | Range over splits |
|---|---|---|
| Uplift model | 82% | 74% to 91% |
| One-line rule | 81% | 71% to 87% |
| Response model | 58% | 51% to 65% |

The first split gave the uplift model 86%, so the average is the fairer number. The uplift model beat the response model in all 40 splits. The splits share customers, so the range is not a confidence interval.

## Demo

```bash
streamlit run app.py
```

Choose an email and a list size to see how many extra visits each method keeps, or describe one customer and see which email is predicted to suit them.

![Demo app](images/demo.jpg)

## Approach

1. **Check the experiment:** group sizes and customer mix match, as they should after random assignment.
2. **Split in half:** choose the learner on one half, and test it once on the other.
3. **Compare** T-, X- and DR-learners (linear and LightGBM) with a response model and the rule.
4. **Score with Qini curves**, using bootstrap intervals on the *differences* between methods.
5. **Score whole policies** (no email, women's or men's) using the random assignment.
6. **Check the test's power** on simulated data. It spots a policy gain of 1.5 visits per 100 almost every time, but a gain of 0.5 only 29% of the time. So a small benefit from personalising isn't ruled out.
7. **Repeat on 40 random splits** to see how much the answer depends on luck.

## Limitations

- One retailer, one campaign, two weeks, in 2008.
- Models learn from visits, because under 1% of customers bought anything. Most of the spend results by group are too noisy to settle.
- There is no data on unsubscribes or email fatigue, the main reasons to leave someone alone.
- I saw average results by buyer type on the full data before splitting it, so the simple rule wasn't chosen blind.
- The intervals in the tables don't cover the luck of the training sample. The 40 splits show part of it.

## Data

[MineThatData E-Mail Analytics Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) by Kevin Hillstrom, 2008. I haven't found a stated licence, so the file isn't included here. The notebook downloads it on first run.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook analysis.ipynb   # full analysis, about 3 minutes
streamlit run app.py             # demo
pytest                           # tests on simulated data with known answers
```

| File | What it does |
|---|---|
| `analysis.ipynb` | The full study |
| `uplift.py` | Data loading, learners and metrics |
| `app.py` | Demo app |
| `test_uplift.py` | Checks that the learners and metrics recover known effects |
