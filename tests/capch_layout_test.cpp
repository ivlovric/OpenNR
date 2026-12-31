// Regression [capch-layout]: headless ImGui (no GPU, no renderer). Draws the Capture tab channel rows
// (LED + checkbox + label, two columns) the way capture_impl.h does, with the Standalone StatusFlags behaviour,
// and checks that every channel checkbox lies inside the window.
#include "imgui.h"
#include "imgui_internal.h"
#include <cstdio>
#include <cstring>

static int g_fail = 0;
static void Check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) g_fail = 1;
}

// Old Standalone Api_StatusFlags: always a full-width stretch table.
static void StatusFlagsOld(const char* const* labels, const bool* on, int count, int columns) {
    int cols = (columns > 0 && columns <= 8) ? columns : 4;
    if (ImGui::BeginTable("##OnrStatusFlags", cols, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoSavedSettings)) {
        for (int i = 0; i < count; ++i) {
            ImGui::TableNextColumn();
            ImGui::Dummy(ImVec2(12.0f, ImGui::GetTextLineHeight()));
            ImGui::SameLine(0.0f, 2.0f);
            ImGui::TextUnformatted(labels[i] ? labels[i] : "");
        }
        ImGui::EndTable();
    }
}

static const char* kLabels[] = { "Color (HDR)", "Depth", "Motion vectors", "Exposure", "Reactive", "Transparency",
                                 "Diffuse albedo", "Specular albedo", "Normals", "Roughness", "Hit distance" };

struct Result { int outside = 0; int found = 0; float worstRight = 0; float winRight = 0; };

static Result DrawChannels(bool oldPath, float winW) {
    Result r;
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(winW, 700));
    ImGui::Begin("cap", nullptr, ImGuiWindowFlags_NoSavedSettings);
    const float winRight = ImGui::GetWindowPos().x + ImGui::GetWindowSize().x - ImGui::GetStyle().WindowPadding.x;
    r.winRight = winRight;
    auto cell = [&](int i) {
        if (oldPath) {
            const char* ledLbl = "";
            bool ledOn = true;
            StatusFlagsOld(&ledLbl, &ledOn, 1, 0);
        } else {
            ImGui::Dummy(ImVec2(11.0f, ImGui::GetFrameHeight()));
        }
        ImGui::SameLine();
        char b[64];
        std::snprintf(b, sizeof b, "%s##capch%d", kLabels[i], i);
        bool v = true;
        ImGui::Checkbox(b, &v);
        ImVec2 mn = ImGui::GetItemRectMin(), mx = ImGui::GetItemRectMax();
        r.found++;
        if (mx.x > winRight || mn.x < ImGui::GetWindowPos().x) r.outside++;
        if (mx.x > r.worstRight) r.worstRight = mx.x;
        // label part must have width: checkbox rect includes the label
        if (mx.x - mn.x < ImGui::GetFrameHeight() + 8.0f) r.outside++;
    };
    auto group = [&](const char* title, const char* id, int first, int last) {
        ImGui::TextDisabled("%s", title);
        if (!oldPath) {
            if (ImGui::BeginTable(id, 2, ImGuiTableFlags_SizingStretchSame)) {
                for (int i = first; i < last; i++) { ImGui::TableNextColumn(); cell(i); }
                ImGui::EndTable();
            }
        } else {
            for (int i = first; i < last; i += 2) {
                cell(i);
                if (i + 1 < last) { ImGui::SameLine(); cell(i + 1); }
            }
        }
    };
    group("Game inputs:", "##capch_game", 0, 6);
    group("Ray reconstruction G-buffer:", "##capch_gb", 6, 11);
    ImGui::End();
    return r;
}

int main() {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1920, 1080);
    io.DeltaTime = 1.0f / 60.0f;
    io.IniFilename = nullptr;
    unsigned char* px; int fw, fh;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;

    const float widths[] = { 420.0f, 560.0f, 800.0f }; for (float w : widths) {
        ImGui::NewFrame();
        Result oldR = DrawChannels(true, w);
        Result newR = DrawChannels(false, w);
        ImGui::Render();
        std::printf("window width %.0f (content right %.0f): old path %d/%d checkboxes outside, right edge %.0f | new path %d/%d outside, right edge %.0f\n",
                    w, oldR.winRight, oldR.outside, oldR.found, oldR.worstRight, newR.outside, newR.found, newR.worstRight);
        char msg[160];
        std::snprintf(msg, sizeof msg, "old StatusFlags layout puts channel checkboxes outside the window (width %.0f)", w);
        Check(oldR.outside > 0, msg);
        std::snprintf(msg, sizeof msg, "new layout keeps all %d channel checkboxes with labels inside the window (width %.0f)", newR.found, w);
        Check(newR.found == 11 && newR.outside == 0, msg);
    }
    ImGui::DestroyContext();
    if (g_fail) { std::printf("CAPCH_LAYOUT FAIL\n"); return 1; }
    std::printf("CAPCH_LAYOUT PASS\n");
    return 0;
}
