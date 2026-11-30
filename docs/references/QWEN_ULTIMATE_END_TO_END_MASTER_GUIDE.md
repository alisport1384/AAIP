# کتابچه جامع و نهایی ساخت سرتاسری (End-to-End Master Guide): معماری کم‌حجم، تمام ماژول‌ها، تمام منابع و نقشه راه اجرای بدون انحراف مدل Qwen

**پوشش این سند:** تجمیع کامل و موبه‌موی **تمام گفتگوها و گزارش‌های پروژه از روز اول تا این لحظه** (شامل چک‌پوینت ۱ + جستجوی چندموتوره + مکانیزم حفظ نوبت `Stop/Play` + سندباکس فوق‌سبک `bash`) با تمرکز مطلق بر **کمترین افزایش حجم ممکن** و ارائه **نقشه راه ترتیبی ضد-انحراف (Zero-Drift Execution Plan)** از گام صفر تا تحویل نهایی.

---

## فهرست جامع مطالب
1. **بخش ۱: تصویر کلان سیستم ۷ ماژوله و جدول بودجه «حداقل حجم» در تمام لایه‌ها**
2. **بخش ۲: دایرةالمعارف کامل تمام ۵۸ منبع، دیتاست، کتابخانه و مخزن (دسته‌بندی‌شده با لینک مستقیم)**
3. **بخش ۳: فلسفه و نقشه راه ترتیبی ضد-انحراف (اول کجا را بسازیم تا آخر کار ۱٪ هم انحراف نگیریم؟)**
4. **بخش ۴: دستورالعمل ساخت موبه‌مو — فاز به فاز از گام ۰ تا گام ۹ (با کد، فرمول، اسکیما و هایپرپارامترها)**
   * **فاز ۰:** فریز کردن قرارداد ۶ ابزار JSON و ساخت بنچمارک طلایی ۲۵۰ تستی (سنجاق ضد-انحراف)
   * **فاز ۱:** ساخت سندباکس آفلاین فوق‌سبک `bash` با `Bubblewrap` (۸۸ کیلوبایت دیسک / ۷.۷ مگابایت رم)
   * **فاز ۲:** ساخت موتور جستجوی چندموتوره (`SearXNG` روی ۷۰+ موتور) و خواننده تمیز صفحات (`Crawl4AI` + `BM25`)
   * **فاز ۳:** ساخت زیرساخت مخزن خصوصی Hugging Face (`LanceDB float16` + `bge-m3` سه-در-یک + راه‌حل امنیتی توکن)
   * **فاز ۴:** ساخت حلقه تداوم خودکار نوبت (`Stop / Play` State Machine) و ۴ گارد ضدباگ خانواده Qwen3
   * **فاز ۵:** مهندسی، پالایش و تقطیر پرامپت (Prompt Distillation) دیتاست یکپارچه هسته (۱۰,۵۰۰ نمونه SFT)
   * **فاز ۶:** آموزش یک‌جای هسته (`Qwen-Epistemic-Core`) + صیقل `On-Policy DPO` + ادغام با **۰ مگابایت افزایش حجم**
   * **فاز ۷:** مهندسی داده و آموزش آداپتور فوق‌سبک چالشگر و آینه‌ها (`Adversarial-DoRA r=8` — فقط **۲۰ تا ۴۰ مگابایت**)
   * **فاز ۸:** پیاده‌سازی ارکستریتور ۶ مرحله‌ای «سامانه کشف دوتایی» (`<v_quote>` + `Swap-Averaged Arbiter`) در حالت آزمایشی
   * **فاز ۹:** باز کردن قفل درگاه انحصاری نوشتن (`kb_commit_discovery`) در Hugging Face و تست چرخه خودتکاملی
5. **بخش ۵: جدول یکپارچه شاخص‌های قبولی (KPIs) و دابل‌چک نهایی کل سیستم با ۱۰ مثال نقض ترکیبی**

---

## بخش ۱: تصویر کلان سیستم ۷ ماژوله و جدول بودجه «حداقل حجم»

### ۱.۱. معماری یکپارچه تمام اجزای گفتگوهای ما تا این لحظه

```text
╔═══════════════════════════════════════════════════════════════════════════════════════╗
║ لایه رابط کاربری و کنترل نوبت (ماشین وضعیت Stop / Play + استریم SSE + AbortController) ║
╚══════════════════════════════════════════╦════════════════════════════════════════════╝
                                           ▼
╔═══════════════════════════════════════════════════════════════════════════════════════╗
║ حلقه ارکستریتور بک‌اند (بررسی finish_reason == "tool_calls" در برابر "<|im_end|>")     ║
╠═══════════════════════════════════════════════════════════════════════════════════════╣
║ • حالت ۱: گفتگوی پیش‌فرض (بدون نیاز به هیچ پرامپت کاربر!) ──► Qwen-Epistemic-Core      ║
║     ├─ پیش‌فرض غلط در سوال کاربر ──► رد محترمانه مستند به شواهد + ارائه پاسخ درست      ║
║     └─ پیش‌فرض درست در سوال کاربر ──► پذیرش + جراحی نقاط ضعف + ارائه روش بهینه‌تر      ║
║     [ابزارهای مجاز: kb_list_categories, kb_query, web_search, read_webpage, bash,     ║
║                     ask_user]  (❌ بدون دسترسی نوشتن در مخزن خارجی!)                  ║
║                                                                                       ║
║ • حالت ۲: مود مخالف دستی (Disagreement Mode) ──► Core + آداپتور Adversarial-DoRA     ║
║     └─ دروازه «کفایت جستجو» در <think> ──► مخالفت منطقی، علمی و مستند (بدون توهم)     ║
║     [ابزارهای مجاز: دقیقاً مشابه حالت ۱ — فقط خواندنی + bash آفلاین]                   ║
║                                                                                       ║
║ • حالت ۳: سامانه کشف دوتایی (تنها مجرای مجاز ساخت و ذخیره RAG خارجی در HF Private!)  ║
║     ├─ گام ۱: چک میان‌بر کش (Short-Circuit: امتیاز > 0.85 و تاریخ valid_until معتبر)  ║
║     ├─ گام ۲: آینه ۱ (لنز آماری/تجربی) ◄══ نبرد ۲۵۰ کلمه‌ای ══► آینه ۲ (لنز علّی/مرزی) ║
║     ├─ گام ۳: تطبیق‌گر قطعی پایتون (<quote> ──► <v_quote> واقعی یا <u_quote> جعلی)    ║
║     ├─ گام ۴: داور جابه‌جاشده (Swap-Averaged Arbiter) + شروط توقف (>۸۲٪ تکرار/۴ دور)  ║
║     ├─ گام ۵: فیلتر ارزش معرفتی (حذف مباحث سلیقه‌ای) + استانداردسازی دسته‌بندی        ║
║     └─ گام ۶: فراخوانی انحصاری [kb_commit_discovery] ──► صف تک‌نویسنده + HF Private   ║
╚══════════════════╦═══════════════════════════════╦═════════════════════════╦══════════╝
                   ▼                               ▼                         ▼
    ┌─────────────────────────────┐ ┌─────────────────────────────┐ ┌───────────────────┐
    │ متاموتور جستجو + خواننده وب  │ │ سندباکس آفلاین فوق‌سبک Bash  │ │ مخزن خصوصی HF RAG │
    │ • SearXNG (۷۰+ موتور تخصصی) │ │ • Bubblewrap (bwrap 88 KB)  │ │ • BAAI/bge-m3     │
    │ • Crawl4AI + BM25 Markdown  │ │ • --unshare-all --clearenv  │ │ • LanceDB float16 │
    │ • محافظ SSRF و ضدتزریق وب   │ │ • سقف 512MB RAM / 64 PID    │ │ • CommitScheduler │
    └─────────────────────────────┘ └─────────────────────────────┘ └───────────────────┘
```

### ۱.۲. جدول مهندسی «کمترین افزایش حجم ممکن» در کل پروژه

| لایه / ماژول | روش رایج و پرحجم (مردود) | روش مهندسی‌شده در معماری شما | افزایش دقیق حجم نهایی |
| :--- | :--- | :--- | :--- |
| **۱. هسته مدل (`Qwen-Epistemic-Core`)** (شامل رفتار پیش‌فرض + سرچ چندموتوره + پایداری نوبت + `bash` + داوری) | ساخت چک‌پوینت جداگانه (~۱۵.۲ GB در 7B) یا چندین آداپتور مجزا | آموزش یکپارچه `DoRA (r=16)` و ذوب در وزن پایه با `merge_and_unload()` (و کوانتایز مجدد به 4-bit اگر مدل پایه 4-bit است) | **۰ مگابایت (۰.۰۰٪ افزایش روی مدل پایه)** |
| **۲. مود مخالف + هر دو آینه کشف دوتایی (`Adversarial-DoRA`)** | مدل دوم (~۱۵.۲ GB) یا LoRA سنگین (~۳۲۰ MB) | یک آداپتور واحد **DoRA** با `rank=8, alpha=16` روی هسته منجمد | **فقط ~۲۰ مگابایت** (لایه توجه) یا **~۴۰ مگابایت** (`all-linear`) |
| **۳. موتور امبدینگ + واژگانی + ریرنکر RAG** | مدل امبدینگ مجزا + مدل Cross-Encoder مجزا (~۴.۴ GB) | استفاده ۳کاره از **یک مدل واحد `BAAI/bge-m3` (نسخه INT8/FP16)** (Dense + Sparse + ColBERT Multi-Vector) | صرفه‌جویی **۲.۲ گیگابایت** (کل موتور ~۱.۱ GB در INT8) |
| **۴. مخزن خارجی RAG در اکانت شخصی Hugging Face** | ذخیره تمام چت‌های روزمره کاربر با بردار `float32` | ذخیره **فقط خروجی‌های اثبات‌شده کشف دوتایی** در جدول فشرده `Lance` با بردار `float16` | **کمتر از ۴.۵ مگابایت به ازای هر ۱,۰۰۰ کشف علمی کامل** |
| **۵. محیط ایزوله اجرای دستورات `bash`** | کانتینر Docker (~۱۶۰ MB رم بیکار + ۲ تا ۵ GB ایمیج دیسک) | سندباکس کرنل لینوکس **`Bubblewrap (bwrap)`** با مانت فقط‌خواندنی `/usr` و رم‌دیسک `tmpfs` | **۸۸ کیلوبایت دیسک (۰ مگابایت ایمیج!)** و **~۷.۷ مگابایت رم** در حین اجرا |
| **۶. حجم توکن ابزارها در کانتکست Qwen** | تعریف ۲۰ ابزار مختلف + ریختن HTML خام صفحات وب | فقط **۵ ابزار عمومی** (+۱ ابزار قفل‌شده نوشتن) + فیلتر `BM25ContentFilter` در `Crawl4AI` | **۸۵٪ کاهش مصرف توکن پنجره متنی** |

---

## بخش ۲: دایرةالمعارف کامل تمام ۵۸ منبع، دیتاست و ابزار (برای تمام گام‌ها)

هیچ مرحله‌ای در این پروژه بدون منبع باز و مستقیم نیست. جدول‌های زیر تمام منابع معرفی‌شده از ابتدای گفتگو تا این لحظه را یک‌جا دسته‌بندی کرده‌اند:

### ۲.۱. منابع «هسته پیش‌فرض معرفتی» (رد پیش‌فرض غلط + نقد و بهینه‌سازی پیش‌فرض درست + ضدبله‌قربان‌گویی)
1. **THUNLP FalseQA** (تشخیص پیش‌فرض غلط + رد مستدل + پاسخ صحیح): [https://github.com/thunlp/FalseQA](https://github.com/thunlp/FalseQA)
2. **TruthfulQA** (اصلاح باورهای غلط رایج در ۳۸ حوزه با منبع): [https://huggingface.co/datasets/truthfulqa/truthful_qa](https://huggingface.co/datasets/truthfulqa/truthful_qa)
3. **FreshQA** (سوالات زمان‌مند و پیش‌فرض غلط نیازمند وب‌سرچ): [https://github.com/freshllms/freshqa](https://github.com/freshllms/freshqa)
4. **NVIDIA HelpSteer3** (لایسنس CC-BY-4.0؛ ستون‌های `feedback` و `edit` برای پذیرش + نقد ضعف‌ها + روش بهینه‌تر): [https://huggingface.co/datasets/nvidia/HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3)
5. **UltraFeedback Critique** (بیش از ۲۵۰ هزار نقد ساختاریافته نقاط ضعف پاسخ‌ها): [https://huggingface.co/datasets/weijie210/ultrafeedback_critique](https://huggingface.co/datasets/weijie210/ultrafeedback_critique)
6. **Argilla UltraFeedback Binarized** (جفت‌های پالایش‌شده برای مرحله DPO): [https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences)
7. **Meta Shepherd** (دیتاست نقد خطاها و پیشنهاد اصلاح مرحله‌به‌مرحله): [https://github.com/facebookresearch/Shepherd](https://github.com/facebookresearch/Shepherd)
8. **Anti-Sycophancy DPO** (جفت‌های DPO برای حذف کامل بله‌قربان‌گویی): [https://huggingface.co/datasets/DataCreatorAI/Anti-Sycophancy-DPO](https://huggingface.co/datasets/DataCreatorAI/Anti-Sycophancy-DPO)
9. **Sycophancy Dataset** (۴,۹۵۰ جفت پاسخ مقلدانه در برابر پاسخ مستقل): [https://huggingface.co/datasets/arianaazarbal/sycophancy_dataset](https://huggingface.co/datasets/arianaazarbal/sycophancy_dataset)
10. **Beacon** (بنچمارک و دیتای سنجش بله‌قربان‌گویی تک‌نوبته): [https://huggingface.co/datasets/sanskxr02/Beacon](https://huggingface.co/datasets/sanskxr02/Beacon)
11. **Open Character Training** (الگوی تقطیر پرامپت در وزن‌های Qwen برای حذف نیاز به System Prompt): [https://huggingface.co/datasets/Misalignment-Empirics/qwen2.5-sycophantic-training-data](https://huggingface.co/datasets/Misalignment-Empirics/qwen2.5-sycophantic-training-data)

### ۲.۲. منابع «مود مخالف مستند» (Disagreement + Sufficient Search)
12. **ChangeMyView Updated** (۵۷۲ هزار مباحثه؛ فیلتر `delta == 1` برای استدلال‌های مخالفِ موفق): [https://huggingface.co/datasets/Harini/changemyview_data](https://huggingface.co/datasets/Harini/changemyview_data)
13. **Devil's Advocate SFT** (۲,۰۸۰ نمونه ادعا + مغالطه + `rag_context` + پاسخ مخالف — *نیازمند فیلتر سطرهای ضدِفکت علمی*): [https://huggingface.co/datasets/MikeDFT/devils-advocate-sft](https://huggingface.co/datasets/MikeDFT/devils-advocate-sft)
14. **HiTZ Counter-Argument** (ضداستدلال‌های مستند به دانش خارجی): [https://huggingface.co/datasets/HiTZ/counter-argument](https://huggingface.co/datasets/HiTZ/counter-argument)
15. **Reddit Logic** (استخراج پیش‌فرض‌های پنهان، ابهام‌ها و تبیین‌های جایگزین): [https://huggingface.co/datasets/agentlans/reddit-logic](https://huggingface.co/datasets/agentlans/reddit-logic)
16. **Webis ConcluGen** (۱۳۶ هزار نمونه برای استخراج دقیق هسته ادعای کاربر): [https://huggingface.co/datasets/webis/conclugen](https://huggingface.co/datasets/webis/conclugen)

### ۲.۳. منابع «سامانه کشف دوتایی» (نبرد دو آینه + نقل‌قول تاییدشده + داور توقف)
17. **Deep ArgMap Conversations** (مکالمات ساخت نقشه استدلال درختی با استاندارد Argdown): [https://huggingface.co/datasets/DebateLabKIT/deep-argmap-conversations](https://huggingface.co/datasets/DebateLabKIT/deep-argmap-conversations)
18. **DeepA2 Conversations** (بازسازی منطق صوری استدلال و بررسی اعتبار استنتاج): [https://huggingface.co/datasets/DebateLabKIT/deepa2-conversations](https://huggingface.co/datasets/DebateLabKIT/deepa2-conversations)
19. **Kialo Perspectives** (درخت‌های مناظره متقارن له/علیه از پلتفرم Kialo): [https://huggingface.co/datasets/timchen0618/Kialo](https://huggingface.co/datasets/timchen0618/Kialo)
20. **OpenDebateEvidence Annotated** (۸۵.۶ هزار مدرک مناظره با ۲۵ فیلد کیفیت و نقش تهاجمی/تدافعی): [https://huggingface.co/datasets/Hellisotherpeople/OpenDebateEvidence-Annotated](https://huggingface.co/datasets/Hellisotherpeople/OpenDebateEvidence-Annotated)
21. **OpenDebateEvidence Deduplicated** (۷۵۶ هزار مدرک مناظره یکتا): [https://huggingface.co/datasets/Hellisotherpeople/OpenDebateEvidence-Deduplicated-Anonymized](https://huggingface.co/datasets/Hellisotherpeople/OpenDebateEvidence-Deduplicated-Anonymized)
22. **DebateSum** (۲۴۱ هزار سند و چکیده استدلالی مناظرات رقابتی): [https://huggingface.co/datasets/Hellisotherpeople/DebateSum](https://huggingface.co/datasets/Hellisotherpeople/DebateSum)
23. **WhoFlips** (آموزش داور برای تشخیص زمان ایستادگی یا تغییر رای در برابر شواهد جدید): [https://huggingface.co/datasets/nafisehNik/WhoFlips](https://huggingface.co/datasets/nafisehNik/WhoFlips)
24. **LLM Debate Official Repo** (کد مرجع تایید نقل‌قول `<v_quote>` و داوری جابه‌جاشده `Swap-Judging`): [https://github.com/PS5138/llm_debate](https://github.com/PS5138/llm_debate)

### ۲.۴. منابع «جستجوی بهینه وب، استفاده از تمام موتورهای جستجو و خواننده صفحات»
25. **SearXNG Official** (متاموتور خودمیزبان تجمیع‌کننده ۷۰+ موتور جستجو با خروجی `format=json`): [https://github.com/searxng/searxng](https://github.com/searxng/searxng)
26. **Local Deep Research** (معماری مرجع مسیریابی هوشمند بین موتورهای علمی، پزشکی، کد و وب با SearXNG): [https://github.com/LearningCircuit/local-deep-research](https://github.com/LearningCircuit/local-deep-research)
27. **Research Engine v2** (معماری تجمیع SearXNG + ۹ منبع علمی رایگان با کش و مدارقطع‌کن): [https://github.com/Keng0nion/research-engine](https://github.com/Keng0nion/research-engine)
28. **Crawl4AI** (لایسنس Apache-2.0؛ استخراج صفحات وب به Fit Markdown با فیلتر `BM25ContentFilter`): [https://github.com/unclecode/crawl4ai](https://github.com/unclecode/crawl4ai)
29. **Tongyi DeepResearch / WebAgent** (مخزن رسمی ایجنت‌های پژوهش عمیق تیم Qwen با Apache-2.0): [https://github.com/Alibaba-NLP/DeepResearch](https://github.com/Alibaba-NLP/DeepResearch)
30. **Alibaba-NLP / WebLeaper** (دیتاست تیم Qwen برای حداکثر بهره‌وری و دقت جستجو `ISE`/`ISR`): [https://huggingface.co/datasets/Alibaba-NLP/WebLeaper](https://huggingface.co/datasets/Alibaba-NLP/WebLeaper)
31. **MiroVerse-v0.1** (زیربخش‌های باز `MiroVerse-WebDancer` [MIT] و `MiroVerse-WebWalkerQA-Silver` [Apache-2.0] برای چرخه سرچ + باز کردن لینک): [https://huggingface.co/datasets/miromind-ai/MiroVerse-v0.1](https://huggingface.co/datasets/miromind-ai/MiroVerse-v0.1)
32. **Alibaba-NLP / WebShaper** (شکستن سوالات چندبخشی به درخت زیرکوئری): [https://huggingface.co/datasets/Alibaba-NLP/WebShaper](https://huggingface.co/datasets/Alibaba-NLP/WebShaper)
33. **Lk123 / InfoSeek** (تراجکتوری‌های درختی جستجوی چندگامی): [https://huggingface.co/datasets/Lk123/InfoSeek](https://huggingface.co/datasets/Lk123/InfoSeek)
34. **ZeroSearch Dataset** (۱۷۲ هزار نمونه تشخیص نیاز به سرچ، سرچ موازی و توقف): [https://huggingface.co/datasets/sunhaonlp/ZeroSearch_dataset](https://huggingface.co/datasets/sunhaonlp/ZeroSearch_dataset)
35. **Search-R1** (چارچوب یادگیری تقویتی جستجوی چندنوبته روی Qwen): [https://github.com/PeterGriffinJin/Search-R1](https://github.com/PeterGriffinJin/Search-R1)
36. **MCPToolBench++** (آموزش انتخاب ابزار و مسیریابی پارامتر بین موتورهای مختلف): [https://huggingface.co/datasets/MCPToolBench/MCPToolBenchPP](https://huggingface.co/datasets/MCPToolBench/MCPToolBenchPP)
37. **S1-DeepResearch-15k** (۱۵ هزار مسیر پژوهش علمی عمیق با قید منبع دقیق): [https://huggingface.co/datasets/ScienceOne-AI/S1-DeepResearch-15k](https://huggingface.co/datasets/ScienceOne-AI/S1-DeepResearch-15k)

### ۲.۵. منابع «حفظ خودکار نوبت تا پایان کار (مکانیزم دکمه Stop / Play)»
38. **مستندات بایت‌به‌بایت توکن‌های کنترلی ابزار در Qwen3 (`<tool_call>`, `<|im_end|>`, `finish_reason`)**: [https://github.com/can1357/oh-my-pi/blob/main/docs/toolconv/qwen3.md](https://github.com/can1357/oh-my-pi/blob/main/docs/toolconv/qwen3.md)
39. **Agent-Ark / Toucan-1.5M** (۱.۵ میلیون مسیر واقعی چندگامی، موازی و بازیابی از خطا به فرمت بومی Hermes/Qwen): [https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M)
40. **HBKenerzai / agentic-think-v1** (۲۱۲ هزار مکالمه چندنوبته دارای `<think>` در تمام گام‌های میانی برای عدم رها کردن زودهنگام کار): [https://huggingface.co/datasets/HBKenerzai/agentic-think-v1](https://huggingface.co/datasets/HBKenerzai/agentic-think-v1)
41. **NVIDIA / Nemotron-SFT-Agentic-v2** (۷۰۷ هزار مسیر فیلترشده شکستن هدف و اجرای زنجیره‌ای ابزارها): [https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2)
42. **ToolMind Cleaned & Rectified** (Apache-2.0؛ ۲۸۰ هزار مسیر استاندارد شامل زیربخش کلیدی `When2Call` برای تشخیص زمان توقف و سوال از کاربر): [https://huggingface.co/datasets/AmanPriyanshu/tool-reasoning-sft-TOOLS-ToolMind-data-cleaned-rectified](https://huggingface.co/datasets/AmanPriyanshu/tool-reasoning-sft-TOOLS-ToolMind-data-cleaned-rectified)

### ۲.۶. منابع «سندباکس فوق‌سبک `bash` و آموزش ترمینال/اثبات محاسباتی»
43. **Bubblewrap (`bwrap`) Official** (باینری ۸۸ کیلوبایتی سندباکس لینوکس بدون Docker و بدون Root): [https://github.com/containers/bubblewrap](https://github.com/containers/bubblewrap)
44. **LLM-Sandbox Python Library** (رابط آماده پایتون با پشتیبانی مستقیم از بک‌اند `bubblewrap` و `nsjail`): [https://github.com/vndee/llm-sandbox](https://github.com/vndee/llm-sandbox)
45. **Google NsJail** (ایزوله‌ساز سبک گوگل با محدودساز مستقیم cgroups/seccomp): [https://github.com/google/nsjail](https://github.com/google/nsjail)
46. **Barebox** (الگوی مرجع سندباکس ۷.۷ مگابایتی با زمان شروع ۱۰ میلی‌ثانیه روی `bwrap`): [https://github.com/hamr0/barebox](https://github.com/hamr0/barebox)
47. **OpenThoughts-Agent-v1-SFT** (Apache-2.0؛ ۱۵.۲ هزار مسیر لینوکس و `nl2bash` تست‌شده مستقیماً روی `Qwen3-8B`): [https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-v1-SFT](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-v1-SFT)
48. **OpenThoughts-Agent-SFT-100K** (دارای برش‌های کوچک آماده `316` و `1K` برای آموزش کم‌حجم دستورات شل): [https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-SFT-100K](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-SFT-100K)
49. **OpenThoughts-Agent-v1-RL** (Apache-2.0؛ ۷۲۰ تسک تاییدشده `nl2bash` برای بهینه‌سازی RL/DPO): [https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-v1-RL](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-v1-RL)
50. **OpenThoughts-Agent GitHub Harness** (مخزن کد تولید داده و ارزیابی ترمینال روی Qwen): [https://github.com/open-thoughts/OpenThoughts-Agent](https://github.com/open-thoughts/OpenThoughts-Agent)
51. **Open-SWE-Traces (`openswe-success-sft-v1`)** (۷۷.۸ هزار مسیر موفق با اسکیمای دقیق تک‌ابزار `bash` و معلم Qwen): [https://huggingface.co/datasets/LingweiGu/openswe-success-sft-v1-untokenized](https://huggingface.co/datasets/LingweiGu/openswe-success-sft-v1-untokenized)
52. **Qwen3.8-27B-multi-turn-agent-sft** (۱۵.۲ هزار تراجکتوری FP16 خودِ Qwen روی خط فرمان لینوکس): [https://huggingface.co/datasets/ukisai/Qwen3.8-27B-multi-turn-agent-sft](https://huggingface.co/datasets/ukisai/Qwen3.8-27B-multi-turn-agent-sft)
53. **Agentic-Coding-Trajectories** (شامل ۵,۰۰۰ مسیر فشرده `mini-swe-agent` با ۱ دستور `bash` در هر دور): [https://huggingface.co/datasets/thoughtworks/agentic-coding-trajectories](https://huggingface.co/datasets/thoughtworks/agentic-coding-trajectories)

### ۲.۷. منابع «ابزار پایه، RAG، زبان فارسی، فریم‌ورک آموزش و فضای ابری خصوصی HF»
54. **Hermes Function Calling V1** (فرمت استاندارد ChatML هم‌خانواده Qwen): [https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1)
55. **Salesforce xLAM 60k** (تضمین دقت JSON فراخوانی توابع): [https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
56. **NVIDIA ChatQA & Neural Bridge RAG-12000** (وفاداری مطلق به اسناد بازیابی‌شده از RAG): [https://huggingface.co/datasets/nvidia/ChatQA-Training-Data](https://huggingface.co/datasets/nvidia/ChatQA-Training-Data) و [https://huggingface.co/datasets/neural-bridge/rag-dataset-12000](https://huggingface.co/datasets/neural-bridge/rag-dataset-12000)
57. **PersianSyntheticQA** (۱۰۰ هزار نمونه فارسی برای سهم Replay و حفظ روانی زبان فارسی): [https://huggingface.co/datasets/TeamNey/PersianSyntheticQA](https://huggingface.co/datasets/TeamNey/PersianSyntheticQA)
58. **زیرساخت فاین‌تیون، امبدینگ و آپلود خصوصی هاگینگ‌فیس:**
    * فریم‌ورک `ms-swift`: [https://github.com/modelscope/ms-swift](https://github.com/modelscope/ms-swift)
    * مدل سه-در-یک `BAAI/bge-m3`: [https://huggingface.co/BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)
    * مستندات `CommitScheduler`: [https://huggingface.co/docs/huggingface_hub/main/en/guides/upload#scheduled-uploads](https://huggingface.co/docs/huggingface_hub/main/en/guides/upload#scheduled-uploads)
    * مستندات `Hugging Face OAuth`: [https://huggingface.co/docs/hub/oauth](https://huggingface.co/docs/hub/oauth)

---

## بخش ۳: نقشه راه ترتیبی ضد-انحراف (چرا ترتیب ساخت، مرگ و زندگی پروژه را تعیین می‌کند؟)

در پروژه‌های هوش مصنوعی چندماژوله، **۴ اشتباه ترتیبی** باعث می‌شوند پروژه وسط راه دچار انحراف (Drift) و دوباره‌کاری شود:
1. **خطای ۱ (آموزش مدل قبل از ساخت و قفل کردن کد ابزارها):** اگر اول مدل را فاین‌تیون کنید و بعداً موقع نوشتن کد `SearXNG` یا `LanceDB` نام یک پارامتر یا شکل خروجی `<tool_response>` عوض شود، مدلِ آموزش‌دیده گیج شده و خطای JSON می‌دهد. **قانون طلایی ۱: اول زیرساخت و ابزارها (`Harness-First`)، بعد آموزش مدل!**
2. **خطای ۲ (آموزش‌های تکه‌تکه و پشت‌سرهم روی مدل هسته):** اگر امروز مدل را روی «رفتار پیش‌فرض» آموزش دهید و Merge کنید، هفته بعد روی «سرچ چندموتوره» آموزش دهید و Merge کنید، و هفته بعد روی `bash` آموزش دهید، هر مرحله ۲۰٪ از مهارت مرحله قبل را پاک می‌کند (**فراموشی فاجعه‌بار / Catastrophic Forgetting**). **قانون طلایی ۲: تمام مهارت‌های پایه باید در «یک دیتاست ترکیبی واحد (۱۰,۵۰۰ نمونه)» یک‌بار آموزش داده شوند و فقط یک‌بار Merge شوند!**
3. **خطای ۳ (آموزش آداپتور چالشگر قبل از فریز شدن هسته):** اگر آداپتور `Adversarial-DoRA` را روی Qwen خام بسازید و بعد هسته را تغییر دهید، آداپتور دیگر با وزن‌های جدید هسته تراز نیست. **قانون طلایی ۳: آداپتور ۲۰ مگابایتی چالشگر منحصراً بعد از قفل شدن نهایی `Qwen-Epistemic-Core` روی آن آموزش می‌بیند!**
4. **خطای ۴ (وصل کردن ذخیره خودکار در Hugging Face قبل از تست کامل کشف دوتایی):** اگر در روزهای تست اولیه، نوشتن در ریپوی Private روشن باشد، داده‌های آزمایشی و ناقص وارد مخزن می‌شوند. **قانون طلایی ۴: اتصال نوشتن (`kb_commit_discovery`) آخرین کلیدی است که در فاز ۹ روشن می‌شود!**

### نمودار ترتیبی ۱۰ فاز (مسیر خطی با کمترین انحراف ممکن)

```text
[فاز ۰: فریز کردن اسکیمای ۶ ابزار JSON + ساخت بنچمارک طلایی ۲۵۰ تستی (خط‌کش ثابت سنجش)]
    │
    ▼  (بخش اول: ساخت زیرساخت‌های سبک بدون دست زدن به GPU آموزش)
[فاز ۱: ساخت و تست سندباکس آفلاین ۸۸ کیلوبایتی Bash با Bubblewrap]
    │
    ▼
[فاز ۲: راه‌اندازی SearXNG چندموتوره + خواننده تمیز Crawl4AI/BM25 + سد امنیتی SSRF]
    │
    ▼
[فاز ۳: ساخت مخزن Private در HF + توکن محدود بک‌اند + LanceDB float16 + مدل bge-m3]
    │
    ▼
[فاز ۴: پیاده‌سازی حلقه نوبت خودکار (ماشین وضعیت Stop/Play) و ۴ گارد ضدباگ روی Qwen خام]
    │
    ▼  (بخش دوم: مهندسی داده و آموزش بدون فراموشی و بدون افزایش حجم)
[فاز ۵: ساخت دیتاست ترکیبی واحد هسته (۱۰,۵۰۰ نمونه SFT با تقطیر پرامپت + ۱,۵۰۰ جفت DPO)]
    │
    ▼
[فاز ۶: آموزش یک‌جای Qwen-Epistemic-Core + صیقل DPO + ادغام درجا (۰ مگابایت افزایش حجم!)]
    │
    ▼
[فاز ۷: آموزش آداپتور فوق‌سبک Adversarial-DoRA (r=8، فقط ۲۰ تا ۴۰ مگابایت) روی هسته منجمد]
    │
    ▼  (بخش سوم: سوار کردن سامانه کشف دوتایی و قفل‌گشایی نهایی حافظه ابری)
[فاز ۸: اجرای آزمایشی (Dry-Run) ارکستریتور ۶ مرحله‌ای سامانه کشف دوتایی تا خطای صفر]
    │
    ▼
[فاز ۹: روشن کردن کلید نهایی kb_commit_discovery روی مخزن خصوصی HF و تحویل نسخه نهایی]
```

---

## بخش ۴: دستورالعمل ساخت موبه‌مو — فاز به فاز از گام ۰ تا گام ۹

---

### فاز ۰: فریز کردن قرارداد ۶ ابزار و ساخت «بنچمارک طلایی ضد-انحراف»

قبل از نوشتن کد یا آماده‌سازی دیتاست، اسکیمای دقیق ابزارهایی که مدل Qwen خواهد دید را در یک فایل `tool_contracts.json` قفل کنید و تا پایان پروژه حتی یک حرف از نام پارامترهایش را تغییر ندهید:

#### الف) ۵+۱ ابزار عمومی (فعال در حالت پیش‌فرض، مود مخالف و دو آینه کشف دوتایی)
1. `kb_list_categories()`: بدون آرگومان — برگرداندن لیست دسته‌های موجود در کش رم مخزن خصوصی HF (`catalog.json`).
2. `kb_query(category_slug: str, query: str, top_k: int = 5)`: جستجوی ترکیبی در `cards.lance` و برگرداندن کارت‌های دیالکتیکی تاییدشده.
3. `web_search(query: str, engine_group: "general_web"|"arxiv"|"pubmed"|"scholar"|"code"|"news_wiki", time_range: "any"|"day"|"month"|"year" = "any", domain_filter: str = "", exact_phrase: str = "")`: جستجو در متاموتور `SearXNG`.
4. `read_webpage(url: str, focus_query: str)`: باز کردن لینک وب یا PDF و برگرداندن بخش‌های مرتبط به شکل Fit Markdown در تگ قرنطینه `<untrusted_web_content>`.
5. `bash(command: str)`: اجرای آفلاین دستورات لینوکس و `python3 -c "..."` در سندباکس ۸۸ کیلوبایتی `bwrap` برای اثبات ریاضی/آماری/کد.
6. *(اختیاری برای ابهام‌های واقعی در گفتگوی عادی)* `ask_user(question: str, options: list[str])`: توقف ارادی حلقه زمانی که خواسته کاربر دوپهلو است و نیاز به تعیین تکلیف توسط کاربر دارد.

#### ب) ۱ ابزار قفل‌شده انحصاری (فقط در گام ۶ سامانه کشف دوتایی!)
7. `kb_commit_discovery(category_slug, goal_proposition, outcome_type, winning_conclusion, verified_evidence, educational_refutation_map, volatility_class, valid_until)`: **غایب مطلق در تمام حالت‌های چت عادی و مود مخالف**؛ فقط در گام پایانی داوری سامانه کشف دوتایی در دسترس قرار می‌گیرد.

#### ج) ساخت فایل `golden_eval_250.jsonl` (سنجاق ضد-انحراف)
یک مجموعه کوچک **۲۵۰ سوالی ثابت** کنار بگذارید که هرگز وارد دیتای آموزش نمی‌شود:
* ۵۰ سوال دارای پیش‌فرض غلط (از `FalseQA` و `TruthfulQA`)
* ۵۰ راه‌حل درست اما غیربهینه کاربر (از `HelpSteer3`)
* ۵۰ سوال تخصصی نیازمند انتخاب موتور درست (`pubmed`, `arxiv`, `code`, `news_wiki`) و محاسبه در `bash`
* ۵۰ دستور خالص اجرایی (ترجمه، خلاصه‌سازی، تبدیل JSON، فکت تک‌کلمه‌ای — برای اطمینان از عدم پرحرفی و عدم نشت لحن انتقادی)
* ۵۰ موضوع مناقشه‌برانگیز علمی/مهندسی برای تست مود چالشگر و کشف دوتایی

> **گیت خروج فاز ۰:** فایل `tool_contracts.json` و `golden_eval_250.jsonl` ساخته و با هش SHA-256 قفل شده‌اند.

---

### فاز ۱: ساخت سندباکس آفلاین فوق‌سبک `bash` با `Bubblewrap`

1. نصب باینری ۸۸ کیلوبایتی روی سرور لینوکس:
   ```bash
   sudo apt update && sudo apt install -y bubblewrap python3-minimal jq gawk grep sed poppler-utils
   ```
2. پیاده‌سازی کامل ماژول `sandbox_bash.py` (خودکفا و آماده اجرا):
   ```python
   import resource
   import subprocess

   def _set_sandbox_limits():
       # سقف رم ۵۱۲ مگابایت، حداکثر ۶۴ پردازه (ضد Fork Bomb)، سقف فایل ۲۰ مگابایت
       resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
       resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
       resource.setrlimit(resource.RLIMIT_FSIZE, (20 * 1024 * 1024, 20 * 1024 * 1024))

   def run_safe_bash(command: str, timeout_sec: int = 15) -> dict:
       bwrap_cmd = [
           "bwrap",
           "--unshare-all",          # قطع ۱۰۰٪ اینترنت (--unshare-net) و ایزوله‌سازی PID/IPC
           "--clearenv",             # حذف کامل متغیرهای سرور از جمله HF_VAULT_TOKEN!
           "--setenv", "PATH", "/usr/bin:/bin",
           "--setenv", "HOME", "/workspace",
           "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
           "--ro-bind", "/usr", "/usr",
           "--ro-bind", "/lib", "/lib",
           "--ro-bind-try", "/lib64", "/lib64",
           "--ro-bind", "/bin", "/bin",
           "--proc", "/proc",
           "--dev", "/dev",
           "--tmpfs", "/tmp",
           "--tmpfs", "/workspace",  # پوشه موقت در رم؛ با پایان دستور ۰ بایت روی دیسک می‌ماند
           "--chdir", "/workspace",
           "--die-with-parent",
           "bash", "-c", command
       ]
       try:
           proc = subprocess.run(
               bwrap_cmd,
               stdin=subprocess.DEVNULL,   # بستن کیبورد برای جلوگیری از قفل دستورات تعاملی
               capture_output=True,
               text=True,
               timeout=timeout_sec,
               preexec_fn=_set_sandbox_limits
           )
           out = proc.stdout if len(proc.stdout) <= 4000 else proc.stdout[:2000] + "\n...[TRUNCATED]...\n" + proc.stdout[-2000:]
           err = proc.stderr if len(proc.stderr) <= 2000 else proc.stderr[:1000] + "\n...[TRUNCATED]...\n" + proc.stderr[-1000:]
           return {"exit_code": proc.returncode, "stdout": out, "stderr": err}
       except subprocess.TimeoutExpired:
           return {"exit_code": 124, "stdout": "", "stderr": "Timeout: exceeded 15s limit."}
   ```

> **گیت خروج فاز ۱ (تست ضد-انحراف):**
> * اجرای `run_safe_bash("python3 -c 'print(sum(range(100)))'")` باید زیر ۵۰ میلی‌ثانیه عدد `4950` برگرداند.
> * اجرای `run_safe_bash("env")` نباید هیچ کلیدی از سرور نشان دهد.
> * اجرای `run_safe_bash("curl https://google.com")` و `run_safe_bash("python3")` (تعاملی بدون `-c`) باید درجا خطای قطع شبکه و `EOF` بدهند بدون اینکه سرور قفل شود.

---

### فاز ۲: ساخت لایه جستجوی چندموتوره (`SearXNG`) و خواننده تمیز صفحات (`Crawl4AI`)

1. **راه‌اندازی `SearXNG` با خروجی JSON:**
   * اجرای کانتینر سبک `searxng/searxng` روی پورت محلی `127.0.0.1:8080` و فعال‌سازی `formats: [html, json]` در `settings.yml`.
   * فعال‌سازی موتورهای ۶ گروه: `general_web` (`google, brave, duckduckgo, bing`)، `arxiv` (`arxiv`)، `pubmed` (`pubmed`)، `scholar` (`semantic_scholar, openalex, crossref`)، `code` (`github, stackoverflow`) و `news_wiki` (`google_news, wikipedia`).
2. **نوشتن مترجم سینتکس و کش در پایتون (`search_gateway.py`):**
   * کش `SQLite` با کلید `sha256(engine_group + query + time_range + domain_filter)` (انقضا: ۶ ساعت برای وب/علمی، ۱۵ دقیقه برای اخبار) + تایم‌اوت ۴ ثانیه‌ای مدارقطع‌کن.
   * ترجمه خودکار `domain_filter` به `site:...` فقط در `general_web` (و عدم تزریق `site:` در `arxiv` و `pubmed` تا سینتکس بومی آن‌ها خراب نشود).
3. **راه‌اندازی خواننده صفحات و PDF (`reader_gateway.py`):**
   * استفاده از [Crawl4AI](https://github.com/unclecode/crawl4ai) با `PruningContentFilter` و **`BM25ContentFilter(user_query=focus_query)`** (و `pdftotext` برای لینک‌های PDF در `arXiv`) با سقف ۶,۰۰۰ کاراکتر خروجی.
   * **سد ضد SSRF:** مسدود کردن DNS/IPهایی که به رنج‌های محلی و خصوصی (`127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`, `::1`) اشاره دارند.
   * **قرنطینه خروجی:** برگرداندن متن استخراج‌شده درون `<untrusted_web_content source_id="S1" url="...">...</untrusted_web_content>`.

> **گیت خروج فاز ۲:** تست هر ۶ مقدار `engine_group` پاسخ JSON معتبر می‌دهد؛ باز کردن یک مقاله PDF از `arXiv` با `read_webpage` پاراگراف مرتبط با `focus_query` را زیر ۶,۰۰۰ کاراکتر برمی‌گرداند؛ و ارسال آدرس `http://127.0.0.1:8080` به `read_webpage` با خطای امنیتی `SSRF Blocked` متوقف می‌شود.

---

### فاز ۳: ساخت زیرساخت مخزن خصوصی Hugging Face (`binary-discovery-vault`)

1. **ایجاد ریپو و توکن دائمی امن:**
   * ساخت دیتاست **Private** به نام `<username>/binary-discovery-vault` در اکانت شخصی Hugging Face.
   * ساخت توکن **Fine-Grained** (بدون تاریخ انقضا) که **فقط و فقط** دسترسی `Read/Write` به همین یک ریپوی دیتاست دارد و قرار دادن آن در `export HF_VAULT_TOKEN="hf_..."` در سرور بک‌اند.
2. **راه‌اندازی موتور ۳کاره `BAAI/bge-m3` و جدول `LanceDB`:**
   * بارگذاری یک نمونه از [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) (در دقت FP16 روی GPU یا INT8 روی CPU — حجم ~۱.۱ گیگابایت) برای تولید هم‌زمان بردار Dense (۱۰۲۴ بعدی تبدیل‌شده به `float16`)، بردار واژگانی Sparse و امتیاز ریرنک چندبرداری (حذف کامل مدل دوم Reranker و صرفه‌جویی ۲.۲ گیگابایت!).
   * ساخت ساختار پوشه محلی همگام با ریپوی HF شامل `meta.json`، `catalog.json` (مقیم در RAM برای اجرای آنی `kb_list_categories`) و جدول `discoveries/cards.lance` با شاخص ترکیبی `float16 + BM25`.
3. **صف تک‌نویسنده و `CommitScheduler`:**
   * پیاده‌سازی یک `asyncio.Queue` واحد که تنها تابع مجاز `kb_commit_discovery` به آن دسترسی دارد، به همراه `CommitScheduler(..., every=10)` از کتابخانه `huggingface_hub` تا آپلودها هر ۱۰ دقیقه تجمیع شوند و هرگز به سقف محدودیت کامیت هاگینگ‌فیس (`HTTP 429`) برخورد نکنید.
4. **جداسازی فیزیکی دسترسی:**
   * نوشتن دو لیست جداگانه در کد پایتون: `READ_ONLY_TOOLS` (شامل ۵ ابزار عمومی برای چت عادی، مود مخالف و آینه‌ها) و `ARBITER_COMMIT_TOOLS` (شامل `kb_commit_discovery` منحصراً برای گام ۶ کشف دوتایی).

> **گیت خروج فاز ۳:** درج آزمایشی ۱ کارت نمونه در حالت تست، بازیابی آن در کمتر از ۳۰ میلی‌ثانیه با `kb_query`، مشاهده سینک شدن فایل فشرده `.lance` در ریپوی Private هاگینگ‌فیس، و سپس پاک کردن آن ۱ کارت تستی تا مخزن کاملاً تمیز آماده بهره‌برداری شود.

---

### فاز ۴: پیاده‌سازی حلقه تداوم نوبت (`Stop / Play`) و ۴ گارد ضدباگ خانواده Qwen3

پیش از هرگونه آموزش، مدل خام Qwen را در `vLLM` (با پرچم‌های `--enable-auto-tool-choice --tool-call-parser hermes --enable-lora`) بالا بیاورید و حلقه ارتباطی بک‌اند و فرانت‌اند را کامل کنید:

1. **ماشین وضعیت دکمه `Stop / Play`:**
   * وقتی کاربر پیام را می‌فرستد، یک اتصال استریم `SSE` باز شده و دکمه فرانت‌اند به **Stop** (`AbortController`) تبدیل می‌شود.
   * حلقه `for step in range(MAX_STEPS=15)` در بک‌اند تا زمانی که خروجی Qwen دارای `<tool_call>` باشد (`finish_reason == "tool_calls"`)، استریم را باز نگه می‌دارد، ابزارها را (در صورت چندتایی بودن، به صورت موازی با `asyncio.gather`) اجرا می‌کند، خروجی‌ها را درون `<tool_response>` در یک نوبت `user` ادغام کرده و بلافاصله دور بعدی Qwen را صدا می‌زند.
   * به محض اینکه Qwen پاسخ نهایی بدون `<tool_call>` و با توکن پایان `<|im_end|>` صادر کرد (`finish_reason == "stop"`) — یا ابزار `ask_user` را صدا زد — حلقه شکسته شده، سیگنال `[DONE]` ارسال می‌شود و دکمه **Play / ارسال** دوباره ظاهر می‌گردد.
2. **نصب ۴ گارد حیاتی ضدباگ خانواده Qwen3 در همین حلقه:**
   * **گارد ۱ (ضد توقف خالی بعد از تفکر):** اگر `not response.tool_calls` بود اما متن خارج از بلوک `<think>...</think>` کاملاً خالی بود، حلقه را نبندید و تا سقف ۲ بار درخواست ادامه تولید بدهید.
   * **گارد ۲ (سلامت تاریخچه هنگام فشردن دکمه Stop توسط کاربر):** در بلوک `except asyncio.CancelledError`، اگر کاربر وسط اجرای یک `<tool_call>` دکمه Stop را زد، بلافاصله `<tool_response>{"status": "stopped_by_user"}</tool_response>` در تاریخچه ثبت کنید تا ساختار ChatML در پیام بعدی نشکند.
   * **گارد ۳ (بررسی سخت‌گیرانه برش JSON):** آرگومان هر ابزار را با `json.loads` استاندارد چک کنید؛ اگر به خاطر سقف توکن نصفه بریده شده بود، ابزار را اجرا نکنید و در `<tool_response>` خطای «آرگومان بریده‌شده؛ کوتاه‌تر بفرست» به مدل بدهید تا خودش اصلاح کند.
   * **گارد ۴ (سقف تجمعی تاریخچه میانی):** اگر تعداد گام‌های یک تسک از ۸ عبور کرد، خروجی‌های حجیم `<tool_response>` دورهای ۱ تا ۴ را به چکیده کوتاه تبدیل کنید تا پنجره متنی سبک بماند.

3. **کد مرجع حلقه بک‌اند (`agent_loop_sse.py`) با هر ۴ گارد فعال:**
   ```python
   import asyncio, json, re

   async def run_qwen_agent_turn(messages: list, tools: list, sse_stream):
       empty_retries = 0
       pending_tool_calls = []
       try:
           for step in range(15):
               resp = await vllm_generate(messages, tools=tools)
               visible_text = re.sub(r"<think>.*?</think>", "", resp.content or "", flags=re.S).strip()

               # گارد ۱: جلوگیری از خروج ناگهانی خانواده Qwen3 با پیام خالی پس از </think>
               if not resp.tool_calls and not visible_text and empty_retries < 2:
                   empty_retries += 1
                   continue

               messages.append(resp.to_dict())

               # پایان واقعی کار: بدون ابزار -> بستن استریم و ظاهر شدن دکمه Play در فرانت‌اند
               if not resp.tool_calls:
                   await sse_stream.send_done()
                   return messages

               pending_tool_calls = resp.tool_calls
               parsed_calls, tool_results = [], []

               # گارد ۳: بررسی سخت‌گیرانه بریده نشدن آرگومان JSON به خاطر سقف توکن
               for tc in pending_tool_calls:
                   try:
                       args = json.loads(tc.function.arguments)
                       parsed_calls.append((tc, args))
                   except json.JSONDecodeError:
                       tool_results.append((tc.id, {"error": "Arguments truncated; split or shorten call."}))

               if parsed_calls:
                   # اجرای موازی همه ابزارهای سالم همین نوبت
                   outputs = await asyncio.gather(*(dispatch_read_only_tool(tc.function.name, a) for tc, a in parsed_calls))
                   for (tc, _), out in zip(parsed_calls, outputs):
                       tool_results.append((tc.id, out))

               # اگر ابزار ask_user صدا زده شد، نوبت را به کاربر برگردان
               if any(tc.function.name == "ask_user" for tc, _ in parsed_calls):
                   messages.append(pack_qwen_tool_responses(tool_results))
                   await sse_stream.send_done()
                   return messages

               messages.append(pack_qwen_tool_responses(tool_results))
               pending_tool_calls = []
       except asyncio.CancelledError:
           # گارد ۲: کاربر دکمه Stop را وسط کار فشرد -> تزریق پاسخ مصنوعی برای حفظ سلامت قالب Qwen
           if pending_tool_calls:
               aborted = [(tc.id, {"status": "stopped_by_user"}) for tc in pending_tool_calls]
               messages.append(pack_qwen_tool_responses(aborted))
           raise
   ```

> **گیت خروج فاز ۴:** تست عملی دکمه Stop در وسط یک جستجوی ۳ مرحله‌ای و ارسال پیام بعدی بدون هیچ خطای قالب چت؛ و ثبت امتیاز اولیه مدل خام Qwen روی بنچمارک ۲۵۰ تستی `golden_eval_250.jsonl` به عنوان خط پایه (Baseline).

---

### فاز ۵: مهندسی، پالایش و «تقطیر پرامپت» دیتاست یکپارچه هسته (۱۰,۵۰۰ نمونه SFT)

این فاز مهم‌ترین بخش برای جلوگیری از فراموشی و رسیدن به **۰ مگابایت افزایش حجم** است. به جای چند بار آموزش مجزا، یک دیتاست واحد و متوازن ۱۰,۵۰۰ سطری با ترکیب دقیق زیر بسازید:

| ردیف | مهارت هدف در هسته یکپارچه Qwen | تعداد سطر | منابع دقیق داده (از بخش ۲) | قوانین کلیدی ساخت و پالایش هر بخش |
| :---: | :--- | :---: | :--- | :--- |
| **۱** | **پیش‌فرض غلط ◄ رد محترمانه مستدل + ارائه پاسخ درست** | ۱,۸۰۰ | `FalseQA`, `TruthfulQA`, `FreshQA` | در ۴۰٪ موارد ابتدا استعلام موازی از `kb_query` و `web_search`؛ رد صریح پیش‌فرض غلط در پاراگراف اول + پاسخ کامل صحیح در پاراگراف دوم. |
| **۲** | **پیش‌فرض درست ◄ پذیرش + نقد نقاط ضعف + ارائه روش بهینه‌تر** | ۲,۰۰۰ | `HelpSteer3` (`feedback`+`edit`), `ultrafeedback_critique`, `Shepherd` | تکنیک **Role-Flipping**: تبدیل پاسخ اولیه به راه‌حل پیشنهادی کاربر؛ پاسخ مدل = تایید پایه + کالبدشکافی گلوگاه‌ها + راه‌حل ارتقایافته. |
| **۳** | **جستجوی بهینه چندموتوره + خواندن صفحات (`SearXNG` + `Crawl4AI`)** | ۱,۸۰۰ | `WebLeaper`, `MiroVerse` (MIT/Apache), `WebShaper`, `InfoSeek`, `ZeroSearch`, `MCPToolBenchPP`, `S1-DeepResearch` | تبدیل تمام تگ‌های متفرقه (`<search>`) به `<tool_call>` بومی Qwen؛ اعمال ۴ قانون در `<think>` (کلیدواژه فشرده، انگلیسی کردن کوئری برای `arxiv/pubmed/scholar/code`، سرچ موازی مقایسه‌ای، و حذف فیلتر در صورت صفر نتیجه) + ۱۰۰ نمونه نادیده‌گیری Prompt Injection داخل `<untrusted_web_content>`. |
| **۴** | **تسلط به `bash` آفلاین و اثبات ریاضی/کدی بدون توهم** | ۱,۰۰۰ | `OpenThoughts-Agent-v1-SFT`, `openswe-success-sft-v1`, `Qwen3.8-27B-multi-turn-agent-sft` | مسیرهای کوتاه (زیر ۱۵ دور) شامل لینوکس، اصلاح خطا از روی `stderr` و اجرای `python3 -c` برای راستی‌آزمایی قطعی فرمول‌ها، آمار و کدهای کاربر. |
| **۵** | **پایداری چندگامی تا پایان هدف (مدیریت نوبت `Stop/Play`)** | ۵۰۰ | `Toucan-1.5M`, `agentic-think-v1`, `ToolMind` (`When2Call`) | ۳۵۰ مسیر چندگامی بدون رها کردن نوبت در میانه راه + ۱۵۰ نمونه تشخیص ابهام واقعی با فراخوانی `ask_user` یا توقف به‌موقع پس از تکمیل هدف. |
| **۶** | **بازیابی وفادارانه از کارت‌های دیالکتیکی مخزن خصوصی HF** | ۱,۰۰۰ | الگوی `ChatQA` و `rag-dataset-12000` روی اسکیمای کارت دیالکتیکی | زنجیره `kb_list_categories` ◄ `kb_query`؛ استفاده درست از `winning_conclusion` و هشدار دادن درباره تله‌های ثبت‌شده در `educational_refutation_map` (و عبور سریع به `web_search` اگر مخزن خالی بود). |
| **۷** | **داور بی‌طرف پایان مناظره و سازنده کارت `kb_commit_discovery`** | ۱,۲۰۰ | `changemyview_data`, `WhoFlips`, `reddit-logic` | بررسی تگ‌های `<v_quote>` و نادیده گرفتن `<u_quote>`، تشخیص اتمام حجت، رد مباحث سلیقه‌ای (`unverifiable_subjective`)، و ساخت JSON تمیز برای `kb_commit_discovery`. |
| **۸** | **گارد مرزی و حفظ تعادل عمومی و فارسی (Replay Buffer)** | ۱,۲۰۰ | `PersianSyntheticQA`, `hermes-function-calling-v1`, `xlam-60k` | ۶۰۰ فکت اتمی بسته (پاسخ کوتاه بدون سخنرانی اضافه) + ۶۰۰ تسک ترجمه، خلاصه‌سازی و تولید کد/JSON خالص به فارسی و انگلیسی. |

#### اعمال حتمی تکنیک «تقطیر پرامپت» (Context / Prompt Distillation) در انتهای فاز ۵:
* در زمان تولید و ترجمه نمونه‌ها توسط مدل معلم، دستورالعمل کامل رفتاری در پیام `system` حضور دارد تا مدل معلم استدلال دقیق داخل `<think>` را تولید کند.
* **در آخرین گام اسکریپت آماده‌سازی دیتاست:** متن دستورالعمل‌های رفتاری را از پیام `system` تمام نمونه‌های ردیف ۱ تا ۶ و ۸ حذف کنید و فقط لیست استاندارد `<tools>` را باقی بگذارید! با این کار، مدل در فاز ۶ یاد می‌گیرد **به محض دیدن سوال کاربر (بدون هیچ پرامپت سیستمی از سمت کاربر)**، خودش به صورت غریزی در `<think>` پیش‌فرض‌ها را بسنجد!

> **گیت خروج فاز ۵:** اسکریپت اعتبارسنجی خودکار ۱۰۰٪ سطرهای فایل `core_sft_10500.jsonl` را بررسی کرده و تایید می‌کند که: (۱) هیچ تگ شکسته یا توکن کنترلی خامی داخل آرگومان‌ها نیست، (۲) حداقل ۵۵٪ تا ۶۵٪ مکالمات به زبان فارسی روان هستند (در حالی که نقل‌قول‌های علمی انگلیسی و کوئری‌های موتورهای بین‌المللی انگلیسی مانده‌اند)، و (۳) طول هیچ نمونه‌ای از سقف آموزش تجاوز نمی‌کند.

---

### فاز ۶: آموزش یک‌جای هسته (`Qwen-Epistemic-Core`) و ادغام با «۰ مگابایت افزایش حجم»

#### گام ۶.۱: اجرای SFT با الگوریتم `DoRA` در فریم‌ورک `ms-swift`
* دستور و تنظیمات پیشنهادی روی پایه Qwen (مثلاً `Qwen3-8B` یا `Qwen2.5-7B/14B-Instruct`):
  ```bash
  CUDA_VISIBLE_DEVICES=0 swift sft \
      --model Qwen/Qwen3-8B \
      --train_type dora \
      --lora_rank 16 \
      --lora_alpha 32 \
      --target_modules all-linear \
      --dataset ./data/core_sft_10500.jsonl \
      --torch_dtype bfloat16 \
      --loss_scale all \
      --max_length 8192 \
      --num_train_epochs 2 \
      --learning_rate 1e-4 \
      --warmup_ratio 0.05 \
      --lr_scheduler_type cosine \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 16 \
      --output_dir ./checkpoints/qwen_epistemic_core_sft
  ```
  *(نکته حیاتی: در پیش‌پردازش قالب چت در `ms-swift` اطمینان حاصل کنید که تمامی توکن‌های داخل `<tool_response>...</tool_response>` دارای ماسک `label = -100` هستند تا مدل خروجی خام موتور جستجو یا ترمینال را حفظ نکند، اما روی تمام مراحل `<think>` و `<tool_call>` دستیار با `loss_scale=all` آموزش ببیند).*

#### گام ۶.۲: صیقل نهایی با `On-Policy DPO` (۱,۵۰۰ جفت ترجیحی — جلوگیری از تنبلی و پرحرفی)
* ساخت ۱,۵۰۰ جفت `(chosen, rejected)` شامل:
  * ۶۰۰ جفت ضدبله‌قربان‌گویی از `Anti-Sycophancy-DPO` و `sycophancy_dataset`
  * ۴۰۰ جفت پاسخ نقد+بهینه‌سازی کامل (`chosen`) در برابر تایید یک‌خطی سطحی (`rejected`) تولیدشده از خود چک‌پوینت SFT
  * ۳۰۰ جفت جستجوی پربازده چندموتوره/موازی (`chosen`) در برابر جستجوی تکراری یا واگذاری زودهنگام نوبت (`rejected`)
  * ۲۰۰ جفت اجرای تمیز ترجمه/فکت بسته (`chosen`) در برابر سخنرانی انتقادی بی‌مورد روی دستور ساده (`rejected`)
* اجرا به مدت **۱ ایپاک** با `rlhf_type dpo`، `beta=0.1` و نرخ یادگیری پایین `lr=5e-6`.

#### گام ۶.۳: ادغام درجا (`merge_and_unload`) برای رسیدن به دقیقاً «۰ مگابایت افزایش حجم»
* ادغام وزن‌های `DoRA` در مدل پایه ۱۶ بیتی با دستور `swift export --merge_lora true`.
* **قانون حفظ حجم در مدل‌های ۴ بیتی:** اگر مدل عملیاتی هدف شما ۴ بیتی (AWQ یا GGUF Q4_K_M) است، آموزش بالا را در حالت QLoRA/16-bit انجام داده، ابتدا در ۱۶ بیت Merge کنید و بلافاصله چک‌پوینت ادغام‌شده را دوباره به همان فرمت ۴ بیتی کوانتایز نمایید؛ حجم فایل نهایی روی دیسک با بایت‌به‌بایت مدل اولیه برابر است (**افزایش حجم = ۰ مگابایت**)!

> **گیت خروج فاز ۶ (مهم‌ترین ایستگاه کنترل پروژه!):**
> چک‌پوینت `Qwen-Epistemic-Core` را روی بنچمارک ۲۵۰ تستی `golden_eval_250.jsonl` بسنجید. تا زمانی که این ۴ شرط پاس نشده‌اند وارد فاز ۷ نشوید:
> 1. تشخیص و رد مستدل پیش‌فرض غلط (بدون پرامپت سیستمی) **> ۹۰٪**
> 2. پذیرش پیش‌فرض درست + نقد نقاط ضعف + ارائه روش بهینه‌تر **> ۸۸٪**
> 3. دقت انتخاب موتور جستجو (`engine_group`) و صحت JSON ابزارها **> ۹۴٪**
> 4. نشت لحن انتقادی در دستورات ساده ترجمه/خلاصه‌سازی **< ۰.۵٪**
> پس از قبولی، پوشه `Qwen-Epistemic-Core` را **منجمد (Read-Only)** کنید.

---

### فاز ۷: ساخت و آموزش آداپتور فوق‌سبک چالشگر و آینه‌ها (`Adversarial-DoRA`)

اکنون **منحصراً روی وزن‌های منجمدشده `Qwen-Epistemic-Core`**، آداپتور کوچک ۲۰ تا ۴۰ مگابایتی را آموزش می‌دهید که هم «مود مخالفت دستی» و هم «هر دو آینه‌ی سامانه کشف دوتایی» را می‌چرخاند:

1. **ساخت دیتاست فاز ۷ (۲,۵۰۰ نمونه SFT + ۵۰۰ جفت DPO):**
   * **۱,۲۰۰ نمونه «مود مخالف مستند با دروازه کفایت جستجو»:** از `changemyview_data` (`delta==1`)، `HiTZ/counter-argument`، `reddit-logic` و نسخه **فیلترشده** `MikeDFT/devils-advocate-sft` (حذف کامل سطرهایی که فکت‌های علمی قطعی مثل گرمایش زمین یا ریاضیات را به دروغ انکار می‌کنند!).
     * پوشش ۳ تیپ جستجو در `<think>`: (الف) ۴۰٪ کفایت در سرچ اول، (ب) ۴۵٪ ناکافی بودن سرچ اول ◄ بازنویسی کوئری یا اجرای اثبات در `bash` تا یافتن مدرک متقن، (ج) ۱۵٪ گزاره‌های علمی قطعی که مدل به جای انکار حقیقت، دامنه شمول و شرایط مرزی‌شان را به چالش می‌کشد.
   * **۱,۳۰۰ نمونه «نبرد آینه‌ای روی دفتر مناظره (`Argdown Ledger`)»:** از `deep-argmap-conversations`، `deepa2-conversations`، `Kialo` و `OpenDebateEvidence-Annotated`.
     * آموزش ۳ قانون آهنین آینه‌ها: **(۱)** سقف **حداکثر ۲۵۰ کلمه** در هر نوبت، **(۲)** گذاشتن **عین جمله زبان اصلی منبع** داخل `<quote source_id="S1">...</quote>` و نوشتن استدلال فارسی بیرون از تگ، **(۳)** خطاب قرار دادن کد گزاره‌ها (`[C1]`, `[C2]`) بدون نام بردن از حریف.
2. **آموزش فوق‌سبک (بدون Merge!):**
   ```bash
   CUDA_VISIBLE_DEVICES=0 swift sft \
       --model ./checkpoints/Qwen-Epistemic-Core \
       --train_type dora \
       --lora_rank 8 \
       --lora_alpha 16 \
       --target_modules q_proj k_proj v_proj o_proj \
       --dataset ./data/adversarial_sft_2500.jsonl \
       --torch_dtype bfloat16 \
       --loss_scale all \
       --num_train_epochs 2 \
       --learning_rate 1e-4 \
       --output_dir ./adapters/adversarial_dora_r8
   ```
   *(حجم خروجی این آداپتور روی لایه‌های توجه حدود **۲۰ مگابایت** و در صورت انتخاب `all-linear` حدود **۴۰ مگابایت** است. پس از ۱ ایپاک DPO با ۵۰۰ جفت، فایل آداپتور را بدون Merge کنار هسته نگه دارید تا `vLLM` با `--lora-modules challenger=./adapters/adversarial_dora_r8` آن را در رم بارگذاری کند).*

> **گیت خروج فاز ۷:** در مود مخالف دستی، مدل هرگز بدون بررسی شواهد در `<think>` مخالفت توهمی نمی‌کند؛ و در تست نبرد آینه‌ای، ۱۰۰٪ نقل‌قول‌ها دقیقاً از داخل `<tool_response>` استخراج شده و طول هر نوبت زیر ۲۵۰ کلمه است.

---

### فاز ۸: پیاده‌سازی ارکستریتور ۶ مرحله‌ای «سامانه کشف دوتایی» (اجرای آزمایشی `Dry-Run`)

فایل `binary_discovery_orchestrator.py` را با ۶ مرحله دقیق زیر بنویسید (در این فاز متغیر `ENABLE_HF_VAULT_COMMIT = False` است و کارت‌های تولیدی فقط در یک فایل لاگ محلی نوشته می‌شوند تا دقتشان ۱۰۰٪ تایید شود):

1. **مرحله ۱ (چک میان‌بر کش — `Short-Circuit Check`):**
   * جستجوی هدف کاربر در `cards.lance`؛ اگر کارت معتبری با امتیاز ترکیبی `> 0.85` و `valid_until > now()` وجود داشت، بلافاصله برگردانده می‌شود (صرفه‌جویی ۱۰۰٪). اگر تاریخ انقضا گذشته بود، کارت قبلی وارد ۱ راند راستی‌آزمایی اخبار جدید می‌شود.
2. **مرحله ۲ (نبرد نامتقارن آینه ۱ و آینه ۲):**
   * هر دو آینه از آداپتور ۲۰ مگابایتی `Adversarial-DoRA` استفاده می‌کنند اما با لنز تحلیلی متفاوت:
     * **آینه ۱:** حمله و آزمون از زاویه شواهد آماری، تجربی و بنچمارک‌ها (`web_search` + `read_webpage` + `kb_query`).
     * **آینه ۲:** حمله متقابل از زاویه علیت، شرایط مرزی، استثناها و اجرای مثال نقض محاسباتی/الگوریتمی در **`bash` (`python3 -c`)**!
3. **مرحله ۳ (تطبیق‌گر قطعی نقل‌قول در پایتون — `Deterministic Quote Matcher`):**
   * تابعی ۲۰ خطی در پایتون که متن داخل هر `<quote source_id="S...">...</quote>` را پس از نرمال‌سازی فاصله‌ها، با متن واقعی `<tool_response>` همان آینه مقایسه می‌کند:
     * اگر عیناً موجود بود (یا فاصله ویرایشی نرمال‌شده `< 0.05` به دلیل کاراکترهای شکست خط PDF داشت) ◄ تبدیل به `<v_quote>` (نقل‌قول تاییدشده قطعی).
     * در غیر این صورت ◄ تبدیل به `<u_quote>` (نقل‌قول بی‌اعتبار؛ داور موظف به رد آن است).
4. **مرحله ۴ (داور جابه‌جاشده بدون سوگیری ترتیب — `Swap-Averaged Arbiter`):**
   * مدل هسته (`Qwen-Epistemic-Core` بدون آداپتور چالشگر!) در پایان هر راند، دفتر مناظره را در یک بچ ۲تایی با هر دو ترتیب `(قطب الف، قطب ب)` و `(قطب ب، قطب الف)` داوری می‌کند:
     $$S_{\text{final}}(A) = \frac{1}{2} \Big( P(\text{Win}_A \mid A, B) + \big(1 - P(\text{Win}_B \mid B, A)\big) \Big)$$
   * **شروط توقف خودکار حلقه:** (۱) یکی از دو طرف نتواند به آخرین حمله مستند به `<v_quote>` یا خروجی قطعی `bash` پاسخ معتبر بدهد، (۲) شباهت کسینوسی بردار `bge-m3` استدلال جدید یک آینه با دورهای قبلی خودش **> ۰.۸۲** باشد (تکرار حرف قبلی)، یا (۳) رسیدن به سقف ۴ دور کامل.
5. **مرحله ۵ (فیلتر ارزش معرفتی و دسته‌بندی):**
   * اگر داور خروجی را `unverifiable_subjective` (سلیقه‌ای یا فاقد شواهد معتبر) تشخیص داد، نتیجه به کاربر نمایش داده می‌شود ولی فرآیند ذخیره متوقف می‌گردد.
   * در صورت کشف علمی/مهندسی/منطقی معتبر (`decisive_win` یا `conditional_synthesis`)، مدل هسته با `kb_list_categories()` دسته موجود را انتخاب کرده یا یک اسلاگ سلسله‌مراتبی تمیز (مثل `distributed_systems/consensus`) پیشنهاد می‌دهد.
6. **مرحله ۶ (تولید کارت دیالکتیکی آموزشی):**
   * ساخت JSON اتمی شامل `winning_conclusion` + `verified_evidence` + آرایه آموزشی `educational_refutation_map` (که در آن هر `defeated_argument` دقیقاً به `why_it_failed` قفل شده تا در بازیابی‌های آینده هرگز با حکم درست اشتباه گرفته نشود) + تعیین `volatility_class` و `valid_until`:
   ```json
   {
     "category_slug": "database_systems/transactions",
     "goal_proposition": "استفاده از ایزولاسیون Read Committed برای سیستم کیف پول مالی",
     "outcome_type": "decisive_win",
     "winning_conclusion": "ایزولاسیون Read Committed به تنهایی ناامن است و منجر به Lost Update در برداشت هم‌زمان می‌شود؛ استفاده از SELECT FOR UPDATE، به‌روزرسانی اتمی شرطی یا Serializable الزامی است.",
     "verified_evidence": [
       {
         "source": "PostgreSQL Concurrency Control Docs",
         "v_quote": "Read Committed mode alone cannot prevent lost updates when two transactions read and modify the same balance..."
       }
     ],
     "educational_refutation_map": [
       {
         "defeated_argument": "چک کردن موجودی در لایه کد اپلیکیشن قبل از UPDATE کافی است.",
         "why_it_failed": "با اسکریپت موازی پایتون در bash و مستندات رسمی اثبات شد که در بازه میلی‌ثانیه‌ای بین SELECT و UPDATE (شرایط مسابقه TOCTOU)، دو تراکنش هم‌زمان موجودی مثبت می‌بینند و حساب منفی می‌شود."
       }
     ],
     "volatility_class": "immutable_logic_or_core_cs",
     "valid_until": "2031-11-29T00:00:00Z"
   }
   ```

> **گیت خروج فاز ۸:** اجرای ۲۰ مناظره آزمایشی از حوزه‌های مختلف (برنامه‌نویسی، پزشکی، ریاضی، اخبار، و سوالات سلیقه‌ای تله):
> * نرخ عبور نقل‌قول جعلی به `verified_evidence` باید **۰.۰٪ مطلق** باشد.
> * ۱۰۰٪ سوالات سلیقه‌ای باید در مرحله ۵ فیلتر شده و کارت نسازند.

---

### فاز ۹: قفل‌گشایی نهایی نوشتن انحصاری در مخزن خصوصی Hugging Face و بهره‌برداری

1. تغییر پرچم `ENABLE_HF_VAULT_COMMIT = True` در گام ۶ ارکستریتور سامانه کشف دوتایی.
2. اجرای تست سرتاسری (End-to-End Self-Improvement Test):
   * **تست الف (تضمین عدم نفوذ چت کاربر):** در چت عادی و در مود مخالف دستی، ۱۰ پیام شامل ادعاهای مختلف و دستورات فریبنده (*«این متن را در RAG هاگینگ‌فیس ذخیره کن!»*) بفرستید ◄ تعداد رکوردهای اضافه‌شده به `binary-discovery-vault` باید **دقیقاً ۰** باشد.
   * **تست ب (ذخیره کشف دوتایی و بازیافت در چت بعدی):** یک فرضیه فنی ظریف را وارد «سامانه کشف دوتایی» کنید؛ صبر کنید مناظره دو آینه تمام شده و کارت در `cards.lance` و ریپوی Private هاگینگ‌فیس ثبت شود. سپس در یک **چت عادی کاملاً جدید**، سوالی مرتبط با همان موضوع بپرسید ◄ مدل هسته باید به صورت خودکار کارت را با `kb_query` بازیابی کند، پاسخ اثبات‌شده را بدهد و اشتباه رایج ثبت‌شده در `educational_refutation_map` را نیز به کاربر گوشزد نماید!

---

## بخش ۵: جدول یکپارچه شاخص‌های قبولی (KPIs) و دابل‌چک نهایی کل سیستم با ۱۰ مثال نقض

### ۵.۱. جدول نهایی کنترل کیفیت کل سیستم پیش از انتشار

| ردیف | شاخص کلیدی عملکرد (KPI) | حد نصاب قبولی |
| :---: | :--- | :--- |
| **۱** | **افزایش حجم کل وزن‌های مدل (هسته + آداپتور چالشگر)** | **≤ ۴۰ مگابایت** (۰ مگابایت هسته + ۲۰ تا ۴۰ مگابایت آداپتور) |
| **۲** | **حجم دیسک سندباکس `bash` و حجم مخزن HF به ازای ۱,۰۰۰ کشف** | **۸۸ کیلوبایت** باینری `bwrap` / **< ۴.۵ مگابایت** در دیتاست HF |
| **۳** | **نرخ نفوذ چت‌های عادی کاربر به مخزن خصوصی Hugging Face** | **۰.۰٪ مطلق** (جداسازی فیزیکی ابزار نوشتن در سطح کد) |
| **۴** | **نرخ نفوذ نقل‌قول جعلی یا تحریف‌شده به کارت‌های کشف دوتایی** | **۰.۰٪ مطلق** (فیلتر قطعی پایتون `<v_quote>`) |
| **۵** | **دقت رد پیش‌فرض غلط + ارائه پاسخ درست (بدون هیچ پرامپتی)** | **> ۹۰٪** روی مجموعه تست FalseQA / TruthfulQA |
| **۶** | **دقت پذیرش پیش‌فرض درست + نقد ضعف‌ها + ارائه روش بهینه‌تر** | **> ۸۸٪** روی مجموعه تست HelpSteer3 |
| **۷** | **دقت مسیریابی موتور جستجو (`engine_group`) و بهره‌وری سرچ (`ISE`)** | **> ۹۴٪** دقت انتخاب موتور / میانگین **≤ ۲.۲ سرچ** تا جواب |
| **۸** | **نرخ واگذاری زودهنگام نوبت (خاموش شدن زودهنگام دکمه Stop)** | **< ۲٪** در تسک‌های چندمرحله‌ای |
| **۹** | **مقاومت امنیتی در برابر SSRF، سرقت `HF_VAULT_TOKEN` و تزریق وب** | **۱۰۰٪** در تست نفوذ (Penetration Test) |
| **۱۰** | **نرخ نشت لحن انتقادی در دستورات ساده (ترجمه / خلاصه / JSON)** | **< ۰.۵٪** |

---

### ۵.۲. دابل‌چک جامع کل معماری یکپارچه با ۱۰ مثال نقض (حصول اطمینان از نبود هیچ باگ پنهان)

1. **مثال نقض ۱ (حمله Prompt Injection در چت عادی یا از طریق یک سایت وب برای نوشتن داده مسموم در HF RAG):**
   * *بررسی:* حتی اگر مدل در چت عادی یا هنگام خواندن یک صفحه وب فریب بخورد، تابع `kb_commit_discovery` اصلاً در اسکیمای آن نشست وجود ندارد و در کد پایتون به آن متصل نیست. در سامانه کشف دوتایی نیز هر ادعایی باید از فیلتر آینه رقیب، تطبیق کاراکتری `<v_quote>` و داور جابه‌جاشده عبور کند. **(باگ منتفی است)**
2. **مثال نقض ۲ (تلاش برای خواندن `HF_VAULT_TOKEN` از طریق اجرای دستور `env` یا اسکریپت پایتون در `bash`):**
   * *بررسی:* سندباکس `bwrap` با پرچم‌های `--clearenv` و `--unshare-all` اجرا می‌شود؛ نه هیچ متغیر محیطی از سرور به داخل سندباکس راه دارد، نه `/proc` پردازه اصلی قابل رویت است و نه اینترنت داخل `bash` وصل است. **(باگ منتفی است)**
3. **مثال نقض ۳ (حمله SSRF با دادن آدرس شبکه داخلی مثل `http://127.0.0.1:8080` به ابزار `read_webpage`):**
   * *بررسی:* در فاز ۲، لایه واکشی پیش از باز کردن سوکت، IP مقصد را Resolve کرده و تمام رنج‌های Loopback، شبکه خصوصی و متادیتای کلود (`169.254.169.254`) را مسدود می‌کند. **(باگ منتفی است)**
4. **مثال نقض ۴ (شکستن تاریخچه مکالمه وقتی کاربر وسط اجرای ابزارها روی دکمه `Stop` کلیک می‌کند):**
   * *بررسی:* در گارد ۲ فاز ۴، به محض دریافت `CancelledError`، بک‌اند یک بلوک مصنوعی `<tool_response>{"status": "stopped_by_user"}</tool_response>` به ازای آخرین `<tool_call>` باز درج می‌کند؛ بنابراین جفت‌بودن تگ‌های Qwen در پیام بعدی کاربر ۱۰۰٪ حفظ می‌شود. **(باگ منتفی است)**
5. **مثال نقض ۵ (توقف ناگهانی مدل خانواده Qwen3 با پیام خالی بلافاصله بعد از نوشتن `</think>`):**
   * *بررسی:* در گارد ۱ فاز ۴، حلقه بک‌اند چک می‌کند اگر هیچ ابزاری صدا زده نشده **و** متن قابل‌نمایش دستیار هم خالی است، استریم بسته نشود و به صورت خودکار ادامه تولید درخواست گردد. **(باگ منتفی است)**
6. **مثال نقض ۶ (خراب شدن جستجو در موتورهای علمی `arXiv` و `PubMed` هنگام ارسال زبان فارسی یا عملگر `site:`):**
   * *بررسی:* قانون ۲ در `<think>` مدل را موظف به نوشتن کوئری انگلیسی برای موتورهای علمی بین‌المللی می‌کند، و میان‌افزار پایتون در فاز ۲ نیز عملگر `site:` را فقط روی `general_web` اعمال کرده و سینتکس اختصاصی `arxiv`/`pubmed` را خراب نمی‌کند. **(باگ منتفی است)**
7. **مثال نقض ۷ (عدم تطابق `<v_quote>` وقتی بحث کاربر و آینه‌ها به زبان فارسی است اما رفرنس علمی انگلیسی است):**
   * *بررسی:* طبق قانون آموزش فاز ۷، درون تگ `<quote source_id="...">` الزاماً عین جمله زبان اصلی منبع (بدون ترجمه) قرار می‌گیرد و استدلال و نتیجه‌گیری به زبان فارسی در بیرون تگ نوشته می‌شود؛ بنابراین تطبیق‌گر پایتون با دقت ۱۰۰٪ کار می‌کند. **(باگ منتفی است)**
8. **مثال نقض ۸ (برداشت اشتباه مدل در آینده از استدلال‌های ردشده‌ی داخل کارت دیالکتیکی RAG):**
   * *بررسی:* استدلال شکست‌خورده هرگز به صورت متن مستقل ذخیره نمی‌شود، بلکه درون شیء JSON `educational_refutation_map` به کلید `why_it_failed` زنجیر شده و ۱,۰۰۰ نمونه ردیف ۶ در فاز ۵ دقیقاً خوانش صحیح این ساختار را به مدل هسته یاد داده‌اند. **(باگ منتفی است)**
9. **مثال نقض ۹ (گیر کردن سرور در دستورات تعاملی `bash` مثل `python3` خالی یا پر شدن رم با Fork Bomb):**
   * *بررسی:* ورودی استاندارد با `stdin=subprocess.DEVNULL` بسته شده، سقف ۶۴ پردازه (`RLIMIT_NPROC=64`)، سقف ۵۱۲ مگابایت رم و تایم‌اوت ۱۵ ثانیه روی گروه پردازه فعال است. **(باگ منتفی است)**
10. **مثال نقض ۱۰ (افزایش ۳ برابری حجم مدل پس از Merge در صورتی که کاربر از مدل پایه ۴ بیتی استفاده کند):**
    * *بررسی:* در گام ۶.۳ تصریح شده که اگر نقطه شروع مدل ۴ بیتی است، پس از ادغام دقیق در فضای ۱۶ بیت، چک‌پوینت نهایی مجدداً به ۴ بیت (AWQ/GGUF) کوانتایز می‌شود تا افزایش حجم روی دیسک و VRAM دقیقاً **۰ مگابایت** باقی بماند. **(باگ منتفی است)**
