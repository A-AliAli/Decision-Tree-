package project;

import weka.classifiers.trees.J48;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.unsupervised.instance.Randomize;
import weka.filters.unsupervised.instance.RemovePercentage;

public class Weka {

	public static void main(String[] args) throws Exception {
		// Load the dataset from a CSV file
		String file_Path = "car.csv"; // Replace with the path to your dataset
		DataSource data_Source = new DataSource(file_Path);
		Instances dataset = data_Source.getDataSet();

		// Set the last column as the target class
		if (dataset.classIndex() == -1) {
			dataset.setClassIndex(dataset.numAttributes() - 1);
		}

		// Randomize the dataset
		Randomize randomizer = new Randomize();
		randomizer.setInputFormat(dataset);
		Instances shuffled_Data = Filter.useFilter(dataset, randomizer);

		// Model 1: 70% training and 30% testing
		Instances training_Set70 = split_Data(shuffled_Data, 70, true);
		Instances testing_Set30 = split_Data(shuffled_Data, 70, false);
		System.out.println("Model 1 Results (70% Training - 30% Testing):");
		train_And_Evaluate(training_Set70, testing_Set30);

		// Model 2: 50% training and 50% testing
		Instances training_Set50 = split_Data(shuffled_Data, 50, true);
		Instances testing_Set50 = split_Data(shuffled_Data, 50, false);
		System.out.println("\nModel 2 Results (50% Training - 50% Testing):");
		train_And_Evaluate(training_Set50, testing_Set50);
	}

	private static Instances split_Data(Instances data, double percentage, boolean isTraining) throws Exception {
		// Split the dataset into training and testing sets
		RemovePercentage filter = new RemovePercentage();
		filter.setPercentage(percentage);
		filter.setInvertSelection(isTraining);
		filter.setInputFormat(data);
		return Filter.useFilter(data, filter);
	}

	private static void train_And_Evaluate(Instances trainingData, Instances testingData) throws Exception {
		// Create and train the decision tree classifier
		J48 decision_Tree = new J48();
		decision_Tree.buildClassifier(trainingData);

		// Evaluate the classifier
		weka.classifiers.Evaluation evaluation = new weka.classifiers.Evaluation(trainingData);
		evaluation.evaluateModel(decision_Tree, testingData);

		// Print the accuracy and F1-score
		System.out.println("Accuracy: " + (evaluation.pctCorrect() / 100));
		System.out.println("F1-Score: " + evaluation.weightedFMeasure());

		// Print the decision tree structure
		System.out.println("Decision Tree:");
		System.out.println(decision_Tree);
	}
}