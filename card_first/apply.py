"""Puts the card first (card_first.inc) into a llama.cpp source folder: apply.py <source>. Every place it goes to must be
there exactly once; otherwise llama.cpp changed around it and the build stops here, rather than go out without it."""
import pathlib, shutil, sys

common = pathlib.Path(sys.argv[1]) / "common"
here = pathlib.Path(__file__).parent


def edit(name, inc, pairs):
    f = common / name
    s = f.read_text()
    if inc not in s:
        for old, new in pairs:
            if s.count(old) != 1:
                sys.exit(f"card_first: common/{name} has {s.count(old)} of: {old.strip()}")
            s = s.replace(old, new)
        f.write_text(s)
    shutil.copy(here / inc, common / inc)
    print("card_first: in", f)


head = "enum common_params_fit_status common_fit_params(\n"
end = ("    const int64_t t1_us = llama_time_us();\n"
       "    LOG_TRC(\"%s: fitting params to free memory took %.2f seconds")
edit("fit.cpp", "card_first.inc", [
    (head, '#include "card_first.inc"\n\n' + head),
    (end, """    if (status == COMMON_PARAMS_FIT_STATUS_SUCCESS) {
        try {
            jacket_card_first(paths_model, mparams, cparams, tensor_split, tensor_buft_overrides, margins, extra, log_level);
        } catch (const std::exception & e) { // llama.cpp's own share stays
            LOG_WRN("%s: the card first: %s\\n", __func__, e.what());
        }
    }
""" + end)])

apply = """void common_fit_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams) {
    if (!params.fit_params) {
"""
edit("common.cpp", "card_first_unfitted.inc", [
    (apply, '#include "card_first_unfitted.inc"\n\n' + apply + "        jacket_card_first_unfitted(params, mparams, cparams);\n")])
