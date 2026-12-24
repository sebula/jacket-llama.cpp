// card_first.inc (jacket-llama.cpp, MIT): which GPU a model goes to when nobody says. Included by llama.cpp's
// common/fit.cpp (card_first/apply.py puts it there) and run at the end of --fit, once llama.cpp has found that the
// model fits the GPUs, and with -fit off (card_first_unfitted.inc). llama.cpp then shares the layers by free memory; with an NVIDIA card beside the Mac's own GPU
// most of them go to the Mac's, which has more memory and is slower. Here the card gets as many as fit, all of them if
// it can, and the Mac's GPU the rest. The context size stays what --fit made it, and so does the memory it leaves free
// (--fit-target). A split of the user's (-ts), other split modes and any other set of GPUs are left alone.

void jacket_card_first(
        const std::vector<std::string> & paths_model, llama_model_params * mparams, const llama_context_params * cparams,
        float * tensor_split, const llama_model_tensor_buft_override * overrides, const size_t * margins,
        const common_fit_extra_model * extra, ggml_log_level log_level) {
    if (tensor_split == nullptr || mparams->split_mode != LLAMA_SPLIT_MODE_LAYER || mparams->n_gpu_layers == 0 ||
        (overrides != nullptr && overrides->pattern != nullptr)) {
        return;
    }
    for (size_t i = 0; i < llama_max_devices(); i++) {
        if (tensor_split[i] != 0.0f || (mparams->tensor_split != nullptr && mparams->tensor_split[i] != 0.0f)) {
            return;
        }
    }

    constexpr int64_t MiB = 1024*1024;
    std::vector<ggml_backend_dev_t> devs;
    uint32_t n_layer = 0, n_skip = 0, n_ctx_train = 0, n_expert = 0;
    int card = -1, mac = -1;

    // what each GPU would hold with the first n of n_all layers on the card
    int n_all = 1;
    auto measure = [&](int n) {
        std::vector<float> split(llama_max_devices(), 0.0f);
        if (card >= 0) {
            // half a layer away from the boundary, so rounding cannot move one
            split[card] = n >= n_all ? 1.0f : n - 0.5f;
            split[mac]  = n >= n_all ? 0.0f : n_all - n + 0.5f;
        }
        llama_model_params mp = *mparams;
        mp.tensor_split = split.data();
        auto res = common_get_device_memory_data_impl(paths_model, &mp, cparams, devs, n_layer, n_skip, n_ctx_train, n_expert, nullptr, log_level);
        return std::make_pair(res, split);
    };

    // the GPUs, without loading anything for them
    if (ggml_backend_reg_by_name("CUDA") == nullptr || ggml_backend_reg_by_name("MTL") == nullptr) {
        return;
    }
    auto first = measure(0).first;
    if (devs.size() != 2) {
        return;
    }
    for (int i = 0; i < 2; i++) {
        const std::string reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(devs[i]));
        if (reg == "CUDA") { card = i; }
        if (reg == "MTL")  { mac  = i; }
    }
    if (card < 0 || mac < 0) {
        return;
    }
    n_all = n_layer + n_skip + 1; // and the output layer
    if (mparams->n_gpu_layers > 0) {
        n_all = std::min(n_all, (int) mparams->n_gpu_layers);
    }

    // a draft model or an MTP context comes after this one: its memory is kept free on the card
    int64_t reserve = 0;
    if (extra != nullptr) {
        std::vector<ggml_backend_dev_t> devs_x;
        uint32_t a = 0, b = 0, c = 0, d = 0;
        common_fit_loaded main;
        llama_context_params cp = *extra->cparams;
        cp.n_ctx = cparams->n_ctx;
        if (extra->shares_compute) {
            common_get_device_memory_data_impl(paths_model, mparams, cparams, devs_x, a, b, c, d, &main, log_level);
            cp.ctx_other = main.ctx.get();
        }
        const auto res = common_get_device_memory_data_impl(extra->paths_model, extra->mparams, &cp, devs_x, a, b, c, d, nullptr, log_level);
        for (size_t i = 0; i < devs_x.size(); i++) {
            reserve += res[i].mb.total() - (extra->shares_model ? (int64_t) res[i].mb.model : 0);
        }
    }

    const int64_t room = first[card].free - (int64_t) margins[card] - reserve;
    auto fits = [&](const std::vector<llama_device_memory_data> & m) {
        return (int64_t) m[card].mb.total() <= room && (int64_t) m[mac].mb.total() <= (int64_t) m[mac].free - (int64_t) margins[mac];
    };

    // all of it; else as many as its size says, then one by one to the most that fit (few steps: layers are much alike)
    int best = 0;
    std::vector<float> best_split;
    auto attempt = [&](int n) {
        const auto m = measure(n);
        const bool ok = fits(m.first);
        LOG_TRC("jacket_card_first: %d of %d layers on the card: %" PRId64 " of %" PRId64 " MiB%s\n", n, n_all,
            (int64_t) m.first[card].mb.total()/MiB, room/MiB, ok ? "" : ", too much");
        if (ok && n > best) { best = n; best_split = m.second; }
        return std::make_pair(ok, (int64_t) m.first[card].mb.total());
    };
    const auto all = attempt(n_all);
    if (!all.first && room > 0 && all.second > 0) {
        int n = std::max<int64_t>(1, std::min<int64_t>(n_all - 1, n_all * room / all.second));
        const bool ok = attempt(n).first;
        for (int step = 0; step < 6; step++) {
            n += ok ? 1 : -1;
            if (n < 1 || n >= n_all || attempt(n).first != ok) {
                break;
            }
        }
    }
    if (best == 0) {
        return; // not even one layer: llama.cpp's own share stays
    }
    std::copy(best_split.begin(), best_split.end(), tensor_split);
    mparams->tensor_split = tensor_split;
    LOG_INF("%s: %d of %d layers on %s, the rest on %s (-ts sets another split)\n", __func__, best, n_all,
        ggml_backend_dev_name(devs[card]), ggml_backend_dev_name(devs[mac]));
}
