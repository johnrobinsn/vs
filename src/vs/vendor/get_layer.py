"""Resolve activation layer names to torch.nn classes."""

import difflib

import torch


def get_layer(l_name, library=torch.nn):
    all_torch_layers = [x for x in dir(torch.nn)]
    match = [x for x in all_torch_layers if l_name.lower() == x.lower()]
    if len(match) == 0:
        close_matches = difflib.get_close_matches(
            l_name, [x.lower() for x in all_torch_layers]
        )
        raise NotImplementedError(
            f"Layer with name {l_name} not found in {library}.\n "
            f"Closest matches: {close_matches}"
        )
    elif len(match) > 1:
        close_matches = difflib.get_close_matches(
            l_name, [x.lower() for x in all_torch_layers]
        )
        raise NotImplementedError(
            f"Multiple matches for layer with name {l_name} in {library}.\n "
            f"All matches: {close_matches}"
        )
    else:
        return getattr(library, match[0])
