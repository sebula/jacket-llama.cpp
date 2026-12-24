// card_first_unfitted.inc (jacket-llama.cpp, MIT): the card first (card_first.inc) with -fit off, which apps use when they
// know that a model fits. Included by llama.cpp's common/common.cpp. Only the share between the GPUs is set: a model that
// does not fit them stays as llama.cpp has it.

void jacket_card_first(
        const std::vector<std::string> & paths_model, llama_model_params * mparams, const llama_context_params * cparams,
        float * tensor_split, const llama_model_tensor_buft_override * overrides, const size_t * margins,
        const common_fit_extra_model * extra, ggml_log_level log_level);

static void jacket_card_first_unfitted(common_params & params, llama_model_params & mparams, llama_context_params & cparams) {
    try {
        // the draft model or MTP context that comes after, as common_fit_apply describes it
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
        common_params params_dft = common_base_params_to_speculative(params);
        auto mparams_dft = common_model_params_to_llama(params_dft);
        auto cparams_dft = common_context_params_to_llama(params_dft);
        if (spec_mtp) {
            cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        }
        cparams_dft.n_rs_seq = 0;
        const common_fit_extra_model extra = {
            params_dft.model.get_paths(), &mparams_dft, &cparams_dft, !has_draft, params.speculative.draft.ctx_paired,
        };
        jacket_card_first(params.model.get_paths(), &mparams, &cparams, params.tensor_split, params.tensor_buft_overrides.data(),
            params.fit_params_target.data(), has_draft || spec_mtp ? &extra : nullptr,
            params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR);
    } catch (const std::exception & e) { // llama.cpp's own share stays
        LOG_WRN("%s: the card first: %s\n", __func__, e.what());
    }
}
