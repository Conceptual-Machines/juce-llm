/*******************************************************************************
 BEGIN_JUCE_MODULE_DECLARATION

  ID:               juce_agents
  vendor:           Conceptual Machines
  version:          0.6.0
  name:             LLM Agents
  description:      A bounded agent loop on top of juce_llm: the app gives it a model, tools
                    and a budget, and it runs until the work is done or a limit is reached.
  website:          https://github.com/Conceptual-Machines/juce-llm
  license:          MIT
  minimumCppStandard: 23

  dependencies:     juce_core, juce_llm

 END_JUCE_MODULE_DECLARATION
*******************************************************************************/

#pragma once

#include <juce_core/juce_core.h>
#include <juce_llm/juce_llm.h>

// clang-format off
#include "agents/AgentTypes.h"
#include "agents/AgentRuntime.h"
#include "agents/LlmToolModel.h"
// clang-format on
