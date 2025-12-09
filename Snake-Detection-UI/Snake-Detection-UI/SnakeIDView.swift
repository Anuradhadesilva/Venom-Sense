//
//  SnakeIDView.swift
//  Snake-Detection-UI
//
//  Created by De Silva Anuradha on 2025-12-03.
//

import SwiftUI
import CoreML
import Vision
import PhotosUI

struct SnakeIDView: View {
    
    // --- State Variables ---
    @State private var selectedItem: PhotosPickerItem?
    @State private var selectedImage: UIImage?
    @State private var classificationResult: String = "Select an image to identify"
    @State private var confidenceLevel: String = ""
    @State private var showWarning: Bool = true
    
    // --- 1. Load the Core ML Model ---
    // Xcode automatically generated the class 'SnakeClassifier' when you dragged the .mlpackage file in.
    private var model: VNCoreMLModel? = {
        do {
            let config = MLModelConfiguration()
            // 'SnakeClassifier' matches your file name 'SnakeClassifier.mlpackage'
            let coreMLModel = try SnakeClassifier(configuration: config).model
            return try VNCoreMLModel(for: coreMLModel)
        } catch {
            print("Error loading Core ML model: \(error.localizedDescription)")
            return nil
        }
    }()
    
    // --- 2. User Interface ---
    var body: some View {
        NavigationStack {
            VStack(spacing: 20) {
                
                // Image Display Area
                if let selectedImage {
                    Image(uiImage: selectedImage)
                        .resizable()
                        .scaledToFit()
                        .frame(height: 300)
                        .cornerRadius(12)
                        .shadow(radius: 5)
                        .padding(.horizontal)
                } else {
                    // Placeholder when no image is selected
                    ZStack {
                        RoundedRectangle(cornerRadius: 12)
                            .fill(Color(.systemGray6))
                            .frame(height: 300)
                        
                        VStack {
                            Image(systemName: "photo.badge.plus")
                                .font(.system(size: 50))
                                .foregroundStyle(.gray)
                            Text("No Image Selected")
                                .font(.caption)
                                .foregroundStyle(.gray)
                        }
                    }
                    .padding(.horizontal)
                }
                
                // Results Area
                VStack(spacing: 5) {
                    Text(classificationResult)
                        .font(.title)
                        .fontWeight(.bold)
                        .multilineTextAlignment(.center)
                        // Show red text for dangerous snakes
                        .foregroundStyle(isDangerous(classificationResult) ? .red : .primary)
                    
                    if !confidenceLevel.isEmpty {
                        Text(confidenceLevel)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding()
                .frame(maxWidth: .infinity)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(10)
                .padding(.horizontal)
                
                Spacer()
                
                // Photo Picker Button
                PhotosPicker(selection: $selectedItem, matching: .images) {
                    Label("Select from Photos", systemImage: "photo.on.rectangle")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                        .padding()
                        .background(Color.blue)
                        .foregroundStyle(.white)
                        .cornerRadius(12)
                }
                .padding(.horizontal)
                .padding(.bottom, 20)
                
            }
            .navigationTitle("Snake Identifier")
            .onChange(of: selectedItem, perform: loadAndClassifyImage)
            .alert("⚠️ SAFETY WARNING", isPresented: $showWarning) {
                Button("I Understand", role: .cancel) { }
            } message: {
                Text("This app is an educational tool powered by AI. \n\nIT CAN MAKE MISTAKES.\n\nNever touch a snake based on this app's result. If bitten, seek medical attention immediately.")
            }
        }
    }
    
    // Helper to check for dangerous snake names
    func isDangerous(_ text: String) -> Bool {
        let dangerKeywords = ["Viper", "Cobra", "Krait"]
        return dangerKeywords.contains { text.contains($0) }
    }
    
    // --- 3. Logic: Load Image ---
    private func loadAndClassifyImage(from item: PhotosPickerItem?) {
        guard let item = item else { return }
        
        Task {
            do {
                if let data = try await item.loadTransferable(type: Data.self) {
                    if let uiImage = UIImage(data: data) {
                        await MainActor.run {
                            self.selectedImage = uiImage
                            self.classificationResult = "Analyzing..."
                            self.confidenceLevel = ""
                        }
                        // Run the AI
                        classifyImage(image: uiImage)
                    }
                }
            } catch {
                print("Error loading image: \(error.localizedDescription)")
            }
        }
    }
    
    // --- 4. Logic: Run Core ML Prediction ---
    private func classifyImage(image: UIImage) {
        guard let model = self.model else {
            self.classificationResult = "Model Error"
            return
        }
        
        // Convert UIImage to CIImage (required for Vision)
        guard let ciImage = CIImage(image: image) else {
            self.classificationResult = "Image Error"
            return
        }
        
        // Create the request
        let request = VNCoreMLRequest(model: model) { request, error in
            DispatchQueue.main.async {
                if let error = error {
                    self.classificationResult = "Error: \(error.localizedDescription)"
                    return
                }
                
                // Get the top result
                guard let results = request.results as? [VNClassificationObservation],
                      let topResult = results.first else {
                    self.classificationResult = "Unknown"
                    return
                }
                
                // Update UI with results
                // Clean up the label (e.g., "indian_cobra" -> "Indian Cobra")
                let cleanLabel = topResult.identifier
                    .replacingOccurrences(of: "_", with: " ")
                    .capitalized
                
                let confidence = Int(topResult.confidence * 10)
                
                self.classificationResult = cleanLabel
                self.confidenceLevel = "Confidence: \(confidence)%"
            }
        }
        
        // Execute the request
        let handler = VNImageRequestHandler(ciImage: ciImage, options: [:])
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                try handler.perform([request])
            } catch {
                print("Failed to perform classification: \(error.localizedDescription)")
            }
        }
    }
}

#Preview {
    SnakeIDView()
}
